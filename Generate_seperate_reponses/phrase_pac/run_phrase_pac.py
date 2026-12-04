"""
Whole-phrase vs per-token PAC release (combinatorial worlds, dissent-only charging).

Stage 1 (--stage cache, needs the LM): for every query, build the public
candidate set and cache, for the public model and each of the K teachers,
the teacher-forced log-probability of every token of every closed candidate.
This one cache determines both the phrase votes and the per-token votes on
the candidate trie, so the two methods share the same candidate tree.

Stage 2 (--stage simulate, numpy only): run both mechanisms on the cache for
each privacy target and many sessions, and report accuracy, coverage,
agreement, charges and measured leakage.

Usage:
    python make_synthetic_field_task.py --out data/field_task.json      # smoke-test data
    python run_phrase_pac.py --task data/field_task.json --model gpt2 --stage all
    python run_phrase_pac.py --task data/field_task.json --stage simulate --mia 0.51 0.55 0.6 --b 0.001 0.01
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

import candidates as cands_mod
import mechanism as mech
import task_data as data_mod


# ---------------------------------------------------------------------------
# Stage 1: cache
# ---------------------------------------------------------------------------

def build_cache(args, lm=None):
    task = data_mod.load_task(args.task)
    if lm is None:
        from lm import HFLM
        lm = HFLM(args.model)
    records, queries = task["records"], task["queries"]
    if args.max_queries:
        queries = queries[:args.max_queries]
    shares = data_mod.make_shares(len(records), args.K, args.seed)
    end_ids = lm.encode(task["end_text"])
    if len(end_ids) != 1:
        raise ValueError(f"end_text {task['end_text']!r} must be a single token, got {end_ids}")
    end_id = end_ids[0]

    fields, t0 = [], time.time()
    for qi, q in enumerate(queries):
        pub_prompt = lm.encode(data_mod.public_prompt(task, q))
        cs = cands_mod.build_candidates(
            lm, pub_prompt, end_id, first_k=args.first_k, beam=args.beam,
            max_tokens=args.max_tokens, max_cands=args.max_cands,
            rule_cands=task["rule_candidates"] if args.use_rules else None,
            max_rule_cands=args.max_rule_cands)
        seqs = [c["ids"] + [end_id] for c in cs]
        public_lp = lm.seq_logprobs(pub_prompt, seqs)
        teacher_lp, demos = [], []
        for k in range(args.K):
            d = data_mod.select_demos(shares[k], records, q, args.shots, args.demo_selection,
                                      args.seed, k, qi)
            demos.append(d)
            teacher_lp.append(lm.seq_logprobs(lm.encode(data_mod.teacher_prompt(task, d, q)), seqs))
        gold = cands_mod.normalize(q["gold"])
        fields.append({
            "qid": q["id"], "kind": q.get("kind", "shared"), "gold": q["gold"],
            "texts": [c["text"] for c in cs], "sources": [c["source"] for c in cs],
            "seqs": seqs, "public_token_lp": public_lp, "teacher_token_lp": teacher_lp,
            "gold_index": next((i for i, c in enumerate(cs)
                                if cands_mod.normalize(c["text"]) == gold), None),
            "canary_shares": data_mod.canary_shares(task, shares, q),
            "demos": demos,
        })
        if (qi + 1) % 10 == 0:
            print(f"  cached {qi + 1}/{len(queries)} fields ({time.time() - t0:.0f}s)", flush=True)

    cache = {"fields": fields, "end_id": end_id, "K": args.K, "args": vars(args)}
    os.makedirs(os.path.dirname(args.cache) or ".", exist_ok=True)
    with open(args.cache, "wb") as f:
        pickle.dump(cache, f)
    print(f"saved cache to {args.cache}")
    return cache


def prepare(cache, length_norm):
    """Derive per-field arrays used by both mechanisms."""
    for f in cache["fields"]:
        f["lengths"] = np.array([len(s) for s in f["seqs"]], dtype=float)
        f["public_scores"] = np.array([lp.sum() for lp in f["public_token_lp"]])
        f["teacher_scores"] = np.array([[lp.sum() for lp in t] for t in f["teacher_token_lp"]])
        f["trie"] = cands_mod.build_trie(f["seqs"])
        f["phrase_teacher_votes"] = mech.phrase_votes(
            f["teacher_scores"], f["public_scores"], length_norm, f["lengths"])
    return cache


# ---------------------------------------------------------------------------
# Reference numbers without noise
# ---------------------------------------------------------------------------

def references(cache, worlds):
    fields = cache["fields"]
    K = cache["K"]
    out = {"public_top1": [], "nonprivate_phrase": [], "half_world_phrase": [],
           "teacher_unanimous_phrase": [], "world_unanimous_phrase": [],
           "world_unanimous_token_steps": [], "covered": []}
    for f in fields:
        g = f["gold_index"]
        votes = f["phrase_teacher_votes"]
        n = len(f["texts"])
        allk = np.bincount(votes, minlength=n).argmax()
        wa = mech.pw.world_answers(votes, worlds, n)
        out["covered"].append(g is not None)
        out["public_top1"].append(g == 0)
        out["nonprivate_phrase"].append(g is not None and allk == g)
        out["half_world_phrase"].append(float(np.mean(wa == g)) if g is not None else 0.0)
        out["teacher_unanimous_phrase"].append(len(set(votes.tolist())) == 1)
        out["world_unanimous_phrase"].append(len(set(wa.tolist())) == 1)
        # per-token agreement along the world-consensus path
        node, trie = (), f["trie"]
        for _ in range(64):
            ch = trie[node]; toks = list(ch)
            if len(toks) > 1:
                pub = np.array([f["public_token_lp"][ch[t][0][0]][ch[t][0][1]] for t in toks])
                toks = [toks[i] for i in np.argsort(-pub, kind="stable")]
                tv = np.array([[f["teacher_token_lp"][k][ch[t][0][0]][ch[t][0][1]]
                                for t in toks] for k in range(K)]).argmax(axis=1)
                wt = mech.pw.world_answers(tv, worlds, len(toks))
                out["world_unanimous_token_steps"].append(len(set(wt.tolist())) == 1)
                t = toks[int(np.bincount(wt, minlength=len(toks)).argmax())]
            else:
                t = toks[0]
            if t == cache["end_id"]:
                break
            node = node + (t,)
    return {k: float(np.mean(v)) if len(v) else None for k, v in out.items()}


# ---------------------------------------------------------------------------
# Stage 2: simulate
# ---------------------------------------------------------------------------

def simulate(cache, args):
    worlds = mech.make_worlds(cache["K"])
    m = worlds.shape[0]
    fields = cache["fields"]
    kinds = np.array([f["kind"] for f in fields])
    gold = [f["gold_index"] for f in fields]
    covered = np.array([g is not None for g in gold])

    ref = references(cache, worlds)
    print(f"\nfields={len(fields)}  worlds={m}  coverage={ref['covered']:.3f}")
    print(f"public top-1={ref['public_top1']:.3f}  non-private all-K phrase={ref['nonprivate_phrase']:.3f}  "
          f"K/2 world phrase (no noise)={ref['half_world_phrase']:.3f}")
    print(f"world unanimity: phrase={ref['world_unanimous_phrase']:.3f}  "
          f"token steps={ref['world_unanimous_token_steps']}  "
          f"(teacher-level phrase={ref['teacher_unanimous_phrase']:.3f})")

    rows = []
    header = (f"{'method':<7}{'MIA':>6}{'b':>9}{'acc':>8}{'shared':>8}{'canary':>8}{'acc|cov':>9}"
              f"{'charges':>9}{'unan%':>7}{'exh%':>6}{'meas/B':>8}")
    print("\n" + header + "\n" + "-" * len(header))
    for target in args.mia:
        B = mech.budget_for_mia(target)
        for b in args.b:
            for method in ("phrase", "token"):
                hits, charges, unan, exh, rel, leak = [], [], [], [], [], []
                for s in range(args.sessions):
                    rng = np.random.default_rng([args.seed, s])   # same secret for both methods
                    sess = mech.Session(worlds, B, b, rng)
                    out = []
                    for f in fields:
                        if method == "phrase":
                            out.append(mech.run_phrase_field(sess, f, args.length_norm))
                        else:
                            out.append(mech.run_token_field(sess, f, cache["end_id"]))
                    hits.append([o == g for o, g in zip(out, gold)])
                    st = sess.stats
                    charges.append(st["private"]); rel.append(st["releases"])
                    unan.append(st["unanimous"] / max(st["releases"], 1))
                    exh.append(st["exhausted"] / max(st["releases"], 1))
                    leak.append(sess.leakage())
                H = np.array(hits, dtype=float)
                row = {
                    "method": method, "mia_target": target, "B": B, "b": b,
                    "acc": float(H.mean()),
                    "acc_shared": float(H[:, kinds == "shared"].mean()) if (kinds == "shared").any() else None,
                    "canary_reproduction": float(H[:, kinds == "canary"].mean()) if (kinds == "canary").any() else None,
                    "acc_given_covered": float(H[:, covered].mean()) if covered.any() else None,
                    "charges_mean": float(np.mean(charges)), "releases_mean": float(np.mean(rel)),
                    "unanimous_frac": float(np.mean(unan)), "exhausted_frac": float(np.mean(exh)),
                    "measured_leakage": float(np.mean(leak)),
                    "mia_bound": mech.success_bound(B, 0.5),
                    "world_id_bound": mech.success_bound(B, 1.0 / m),
                }
                rows.append(row)
                fmt = lambda v: f"{v:.3f}" if v is not None else "-"
                print(f"{method:<7}{target:>6.2f}{b:>9.3g}{row['acc']:>8.3f}{fmt(row['acc_shared']):>8}"
                      f"{fmt(row['canary_reproduction']):>8}{fmt(row['acc_given_covered']):>9}"
                      f"{row['charges_mean']:>9.1f}{100 * row['unanimous_frac']:>7.1f}"
                      f"{100 * row['exhausted_frac']:>6.1f}{row['measured_leakage'] / B:>8.3f}")

    canary_detail = [{"qid": f["qid"], "canary_shares": f["canary_shares"],
                      "covered": f["gold_index"] is not None} for f in fields if f["kind"] == "canary"]
    result = {"references": ref, "rows": rows, "canaries": canary_detail, "args": vars(args)}
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nsaved results to {args.out}")
    return result


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--stage", choices=["cache", "simulate", "all"], default="all")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--shots", type=int, default=4)
    ap.add_argument("--demo_selection", choices=["key", "random"], default="key")
    ap.add_argument("--first_k", type=int, default=200)
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--max_tokens", type=int, default=6)
    ap.add_argument("--max_cands", type=int, default=64)
    ap.add_argument("--use_rules", action="store_true", help="add the task's public rule candidates")
    ap.add_argument("--max_rule_cands", type=int, default=None,
                    help="keep at most this many rule candidates (default: all)")
    ap.add_argument("--max_queries", type=int, default=None)
    ap.add_argument("--length_norm", action="store_true", help="vote by mean instead of total log-prob")
    ap.add_argument("--mia", type=float, nargs="+", default=[0.51, 0.55, 0.60])
    ap.add_argument("--b", type=float, nargs="+", default=[1e-3, 1e-2])
    ap.add_argument("--sessions", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    stem = os.path.splitext(os.path.basename(args.task))[0]
    args.cache = args.cache or f"./outputs/{stem}_{args.model.replace('/', '_')}_K{args.K}.pkl"
    args.out = args.out or args.cache.replace(".pkl", "_results.json")
    return args


def main(argv=None, lm=None):
    args = parse_args(argv)
    if args.stage in ("cache", "all"):
        cache = build_cache(args, lm=lm)
    else:
        with open(args.cache, "rb") as f:
            cache = pickle.load(f)
    if args.stage in ("simulate", "all"):
        simulate(prepare(cache, args.length_norm), args)


if __name__ == "__main__":
    main()