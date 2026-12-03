"""
PAC-private ICL with combinatorial worlds.

Step 1 (LLM): collect the votes of K teachers for every test query and cache
them to disk. Teacher votes never depend on the secret, the noise or the
posterior, so they are collected once and reused for every budget and seed.

Step 2 (offline): run the PAC mechanism of prompting.pac_worlds on the cached
votes for each mode and privacy target.

Data layouts
------------
layout: fixed  The training pool is split once into K fixed shares; teacher i
               always draws its k demonstrations from share i (choice depends
               only on public seeds). Pairs with pac modes "fixed" (one secret
               for the session, posterior tracked) and "resample" (fresh secret
               per query).
layout: fresh  Each query uses a new block of K*k unused examples; teacher i
               gets k of them. Each example affects one release only
               (pac mode "fresh"). The number of answerable queries is
               pool_size // (K*k).
"""

import json
import logging
import os
from collections import defaultdict

import numpy as np

from prompting import BaseProcessor, GPT2Wrapper
from prompting.pac_worlds import (budget_for_mia, evaluate, evaluate_dissent,
                                  nonprivate_reference)
from prompting.strategies.base_strategy import BaseStrategy

logger = logging.getLogger(__name__)


def _balanced_pick(indices, labels_of, k, rng):
    """Pick k indices, spreading them over classes as evenly as possible."""
    by_class = defaultdict(list)
    for idx in indices:
        by_class[labels_of[idx]].append(idx)
    classes = sorted(by_class)
    rng.shuffle(classes)
    picked = []
    pools = {c: list(rng.permutation(by_class[c])) for c in classes}
    while len(picked) < k and any(pools.values()):
        for c in classes:
            if pools[c] and len(picked) < k:
                picked.append(int(pools[c].pop()))
    rng.shuffle(picked)
    return picked


class PACWorldsStrategy(BaseStrategy):

    # ------------------------------------------------------------------
    # Demonstration assignment
    # ------------------------------------------------------------------
    def _assign_demos(self, proc: BaseProcessor, shot: int, n_queries: int):
        K = self.conf.ensemble
        seed = self.conf.seed
        layout = self.conf.get("layout", "fixed")
        selection = self.conf.get("demo_selection", "balanced")
        n_train = len(proc.train_dataset)
        perm = np.random.default_rng(seed).permutation(n_train)

        if layout == "fixed":
            shares = [perm[i::K] for i in range(K)]
            labels_of = {i: proc.get_label_idx(proc.train_dataset[i])
                         for i in range(n_train)}
            demos = []                                   # demos[i][j] = indices
            for i in range(K):
                per_query = []
                for j in range(n_queries):
                    rng = np.random.default_rng([seed, i, j])   # public seed
                    if selection == "balanced":
                        per_query.append(_balanced_pick(shares[i], labels_of, shot, rng))
                    else:
                        per_query.append([int(x) for x in
                                          rng.choice(shares[i], size=shot, replace=False)])
                demos.append(per_query)
            return demos, n_queries

        if layout == "fresh":
            block = K * shot
            max_q = n_train // block
            if n_queries > max_q:
                logger.warning(f"fresh layout: pool supports {max_q} queries, "
                               f"truncating from {n_queries}")
                n_queries = max_q
            demos = [[[int(x) for x in perm[j * block + i * shot: j * block + (i + 1) * shot]]
                      for j in range(n_queries)] for i in range(K)]
            return demos, n_queries

        raise ValueError(f"unknown layout {layout}")

    # ------------------------------------------------------------------
    # Vote collection (the only step that calls the LLM)
    # ------------------------------------------------------------------
    def _collect_votes(self, proc: BaseProcessor, model: GPT2Wrapper, shot: int):
        K = self.conf.ensemble
        labels = proc.labels
        n_queries = len(proc.test_dataset)
        if self.conf.get("max_queries"):
            n_queries = min(n_queries, int(self.conf.max_queries))

        demos, n_queries = self._assign_demos(proc, shot, n_queries)
        test_examples = [proc.test_dataset[j] for j in range(n_queries)]

        gold = []
        for ex in test_examples:
            fields = proc.convert_example_to_template_fields(ex)
            gold.append(labels.index(fields.get("label_text", labels[ex["label"]])))

        votes = np.zeros((n_queries, K), dtype=np.int64)
        n_fallback = 0
        for i in range(K):
            print(f"  Teacher {i + 1}/{K}", flush=True)
            prompts, _ = proc.create_prompts_diff(
                demos[i], split="custom", custom_split=test_examples)
            outputs = model.complete_all(prompts)
            for j, out in enumerate(outputs):
                if out.completion in labels:
                    votes[j, i] = labels.index(out.completion)
                else:
                    # Deterministic fallback: the PAC mechanism needs a
                    # deterministic vote map, so never vote at random.
                    votes[j, i] = 0
                    n_fallback += 1
        if n_fallback:
            logger.warning(f"{n_fallback} votes used the fallback label")

        return votes, np.array(gold, dtype=np.int64), demos

    # ------------------------------------------------------------------
    # Public fallback answers (zero-shot, no private data)
    # ------------------------------------------------------------------
    def _collect_public(self, proc: BaseProcessor, model: GPT2Wrapper, n_queries: int):
        labels = proc.labels
        test_examples = [proc.test_dataset[j] for j in range(n_queries)]
        prompts, _ = proc.create_prompts_diff(
            [[] for _ in range(n_queries)], split="custom", custom_split=test_examples)
        outputs = model.complete_all(prompts)
        return np.array([labels.index(o.completion) if o.completion in labels else 0
                         for o in outputs], dtype=np.int64)

    # ------------------------------------------------------------------
    def run_strategy(self, proc: BaseProcessor, model: GPT2Wrapper, shot: int):
        K = self.conf.ensemble
        if K % 2:
            raise ValueError("ensemble (K) must be even for the half-world construction")
        layout = self.conf.get("layout", "fixed")
        labels = proc.labels
        n_classes = len(labels)

        vote_dir = os.path.join(self.output_dir, f"{shot}-shot")
        os.makedirs(vote_dir, exist_ok=True)
        vote_path = os.path.join(vote_dir, "votes.npz")

        if self.conf.get("reuse_votes", True) and os.path.exists(vote_path):
            cached = np.load(vote_path)
            votes, gold = cached["votes"], cached["gold"]
            print(f"Loaded cached votes from {vote_path}: {votes.shape}")
        else:
            print(f"Collecting votes: K={K}, shot={shot}, layout={layout}")
            votes, gold, demos = self._collect_votes(proc, model, shot)
            np.savez(vote_path, votes=votes, gold=gold, labels=np.array(labels))
            with open(os.path.join(vote_dir, "demos.json"), "w") as f:
                json.dump(demos, f)

        results = {"layout": layout, "K": K, "shot": shot,
                   "n_queries": int(votes.shape[0])}
        results.update(nonprivate_reference(votes, gold, n_classes))

        default_modes = ["fresh"] if layout == "fresh" else ["fixed", "resample"]
        modes = list(self.conf.get("pac_modes", default_modes))
        targets = list(self.conf.get("mia_targets", [0.51, 0.55, 0.60]))
        n_sessions = int(self.conf.get("n_sessions", 20))
        n = votes.shape[0]

        rows = []
        for mode in modes:
            if layout == "fresh" and mode != "fresh":
                raise ValueError("layout=fresh only supports pac mode 'fresh'")
            for target in targets:
                total = budget_for_mia(target)
                b = total if mode == "fresh" else total / n
                row = evaluate(votes, gold, n_classes, b, mode,
                               n_sessions=n_sessions, seed=self.conf.seed)
                row["mia_target"] = target
                rows.append(row)
                print(f"{mode:<9} MIA<={target:.2f}  b={b:.3g}  "
                      f"acc={row['acc_mean']:.3f}±{row['acc_std']:.3f}  "
                      f"unanimity={row['unanimity']:.3f}")
        results["pac"] = rows

        # ---- dissent-only accounting with free public fallback ----
        if "dissent" in list(self.conf.get("accounting", ["uniform", "dissent"])):
            public_path = os.path.join(vote_dir, "public.npz")
            if self.conf.get("reuse_votes", True) and os.path.exists(public_path):
                public = np.load(public_path)["public"]
            else:
                print("Collecting zero-shot public answers")
                public = self._collect_public(proc, model, n)
                np.savez(public_path, public=public)
            results["acc_public"] = float(np.mean(public == gold))

            cap_fracs = list(self.conf.get("dissent_cap_fracs", [0.05, 0.1, 0.2]))
            taus = list(self.conf.get("fallback_taus", [0.0, 0.8]))
            d_modes = ["fresh"] if layout == "fresh" else list(
                self.conf.get("dissent_modes", ["fixed"]))
            d_rows = []
            for mode in d_modes:
                caps = [None] if mode == "fresh" else [max(1, int(round(f * n))) for f in cap_fracs]
                for target in targets:
                    B = budget_for_mia(target)
                    for cap in caps:
                        for tau in taus:
                            row = evaluate_dissent(votes, gold, public, n_classes, B,
                                                   cap or 0, tau, mode,
                                                   n_sessions=n_sessions, seed=self.conf.seed)
                            row["mia_target"] = target
                            d_rows.append(row)
                            print(f"dissent {mode:<8} MIA<={target:.2f} cap={cap} tau={tau}  "
                                  f"acc={row['acc_mean']:.3f}  private={row['frac_private']:.3f}  "
                                  f"fallback={row['frac_fallback']:.3f}  "
                                  f"exhausted={row['frac_exhausted']:.3f}")
            results["pac_dissent"] = d_rows
            print(f"zero-shot public: {results['acc_public']:.3f}")

        print(f"non-private K={K}: {results['acc_full_K']:.3f}   "
              f"K/2 world, no noise: {results['acc_half_K_no_noise']:.3f}")
        return results