"""
Re-run the combinatorial-worlds PAC mechanism on cached teacher votes,
without calling the LLM.

Usage:
    python simulate_pac_worlds.py outputs/ollama-pacworlds-sst2-fixed/4-shot/votes.npz \
        --modes fixed resample --mia 0.51 0.55 0.60 --sessions 50

    # or sweep per-query budgets directly
    python simulate_pac_worlds.py <votes.npz> --modes fixed --b 1e-6 1e-5 1e-4

    # dissent-only accounting with zero-shot fallback (reads public.npz next to votes.npz)
    python simulate_pac_worlds.py <votes.npz> --accounting dissent --modes fixed \
        --mia 0.51 0.55 --caps 0.05 0.1 0.2 --taus 0 0.7 0.8 0.9
"""

import argparse
import importlib.util
import json
import os

import numpy as np

# Load pac_worlds directly so this script needs only numpy/scipy.
_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "src", "prompting", "pac_worlds.py")
_spec = importlib.util.spec_from_file_location("pac_worlds", _path)
pw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("votes", help="path to votes.npz written by the pac-worlds strategy")
    ap.add_argument("--modes", nargs="+", default=["fixed", "resample"],
                    choices=["fixed", "resample", "fresh"])
    ap.add_argument("--mia", nargs="+", type=float, default=None,
                    help="membership-inference success targets, e.g. 0.51 0.55")
    ap.add_argument("--b", nargs="+", type=float, default=None,
                    help="per-query budgets in nats (alternative to --mia)")
    ap.add_argument("--sessions", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="optional JSON output path")
    ap.add_argument("--accounting", default="uniform", choices=["uniform", "dissent"],
                    help="uniform: every query charged b = B/n; dissent: only private "
                         "releases are charged, with public fallback")
    ap.add_argument("--caps", nargs="+", type=float, default=[0.05, 0.1, 0.2],
                    help="dissent accounting: number of charged releases, as a fraction of n")
    ap.add_argument("--taus", nargs="+", type=float, default=[0.0, 0.8],
                    help="dissent accounting: use the public label when top-label mass < tau")
    ap.add_argument("--public", default=None,
                    help="public.npz with zero-shot answers (default: next to votes.npz)")
    args = ap.parse_args()

    data = np.load(args.votes)
    votes, gold = data["votes"], data["gold"]
    labels = [str(x) for x in data["labels"]]
    n_classes = len(labels)
    n = votes.shape[0]

    ref = pw.nonprivate_reference(votes, gold, n_classes)
    print(f"queries={n}  K={votes.shape[1]}  classes={n_classes}")
    print(f"non-private all K: {ref['acc_full_K']:.4f}   "
          f"K/2 world, no noise: {ref['acc_half_K_no_noise']:.4f}")

    if args.b is None and args.mia is None:
        args.mia = [0.51, 0.55, 0.60]

    if args.accounting == "dissent":
        run_dissent(args, votes, gold, n_classes, ref)
        return

    rows = []
    header = f"{'mode':<9}{'target':>9}{'b':>11}{'acc':>9}{'±':>7}{'unanim':>8}{'MIA bnd':>9}{'meas/charged':>14}"
    print(header)
    print("-" * len(header))
    for mode in args.modes:
        settings = ([("mia", t) for t in args.mia] if args.mia else
                    [("b", x) for x in args.b])
        for kind, value in settings:
            if kind == "mia":
                total = pw.budget_for_mia(value)
                b = total if mode == "fresh" else total / n
            else:
                b = value
            row = pw.evaluate(votes, gold, n_classes, b, mode,
                              n_sessions=args.sessions, seed=args.seed)
            row["target" if kind == "mia" else "b_input"] = value
            rows.append(row)
            ratio = row.get("measured_over_charged")
            ratio_s = f"{ratio:.3f}" if ratio is not None else "-"
            tgt = f"{value:.2f}" if kind == "mia" else "-"
            print(f"{mode:<9}{tgt:>9}{b:>11.3g}{row['acc_mean']:>9.4f}"
                  f"{row['acc_std']:>7.4f}{row['unanimity']:>8.3f}"
                  f"{row['mia_bound']:>9.4f}{ratio_s:>14}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"reference": ref, "rows": rows}, f, indent=2)
        print(f"saved {args.out}")


def run_dissent(args, votes, gold, n_classes, ref):
    public_path = args.public or os.path.join(os.path.dirname(args.votes), "public.npz")
    public = np.load(public_path)["public"]
    n = votes.shape[0]
    print(f"zero-shot public: {np.mean(public == gold):.4f}")
    if args.mia is None:
        raise SystemExit("dissent accounting needs --mia targets")
    header = (f"{'mode':<9}{'target':>8}{'cap':>7}{'tau':>6}{'acc':>9}{'±':>7}"
              f"{'unanim':>8}{'private':>9}{'fallbk':>8}{'exhaust':>9}{'meas/B':>8}")
    print(header)
    print("-" * len(header))
    rows = []
    for mode in args.modes:
        caps = [None] if mode == "fresh" else [max(1, int(round(c * n))) for c in args.caps]
        for target in args.mia:
            B = pw.budget_for_mia(target)
            for cap in caps:
                for tau in args.taus:
                    row = pw.evaluate_dissent(votes, gold, public, n_classes, B, cap or 0,
                                              tau, mode, n_sessions=args.sessions,
                                              seed=args.seed)
                    row["target"] = target
                    rows.append(row)
                    ratio = row.get("measured_over_B")
                    print(f"{mode:<9}{target:>8.2f}{str(cap):>7}{tau:>6.2f}"
                          f"{row['acc_mean']:>9.4f}{row['acc_std']:>7.4f}"
                          f"{row['frac_unanimous']:>8.3f}{row['frac_private']:>9.3f}"
                          f"{row['frac_fallback']:>8.3f}{row['frac_exhausted']:>9.3f}"
                          f"{(f'{ratio:.3f}' if ratio is not None else '-'):>8}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"reference": ref, "rows": rows}, f, indent=2)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()