"""
Combinatorial-worlds PAC-private aggregation for ICL classification.

Setting
-------
The private examples of one block are split into K shares; teacher i owns
share i. A *world* is a subset of K/2 teachers. The secret S is one world,
drawn uniformly at random and kept hidden. Every share lies in exactly half
of the worlds, so each example has membership prior 1/2.

For each query all K teachers vote once (K LLM calls). The answer of world s
is the plurality vote of its K/2 teachers, computed from the stored votes,
so all worlds are evaluated without extra LLM calls. The noise is calibrated
to the covariance of the world answers under the current belief over worlds
(PAC noise determination, Xiao & Devadas 2023; posterior-aware composition,
Zhu et al. 2026). Only the realized world's noised answer is released, and
only its argmax label leaves the curator.

Everything here is pure numpy so the mechanism can be simulated offline on
cached teacher votes.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Dict, List, Optional

import numpy as np
from scipy.optimize import brentq


# ---------------------------------------------------------------------------
# Worlds
# ---------------------------------------------------------------------------

def make_worlds(K: int, max_worlds: int = 4096,
                rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """
    Return a boolean matrix W of shape (m, K); row s marks the K/2 teachers
    in world s. Every teacher appears in exactly m/2 worlds.

    If C(K, K/2) <= max_worlds all subsets are enumerated. Otherwise m/2
    random subsets are drawn and each is paired with its complement, which
    keeps every teacher in exactly half of the worlds.
    """
    if K % 2 != 0 or K < 2:
        raise ValueError("K must be an even number >= 2")
    half = K // 2
    total = math.comb(K, half)

    if total <= max_worlds:
        rows = []
        for subset in combinations(range(K), half):
            row = np.zeros(K, dtype=bool)
            row[list(subset)] = True
            rows.append(row)
        return np.array(rows)

    rng = rng or np.random.default_rng(0)
    n_pairs = max_worlds // 2
    seen = set()
    rows = []
    while len(rows) < 2 * n_pairs:
        subset = tuple(sorted(rng.choice(K, size=half, replace=False)))
        complement = tuple(sorted(set(range(K)) - set(subset)))
        key = min(subset, complement)
        if key in seen:
            continue
        seen.add(key)
        for members in (subset, complement):
            row = np.zeros(K, dtype=bool)
            row[list(members)] = True
            rows.append(row)
    return np.array(rows)


def world_answers(votes: np.ndarray, worlds: np.ndarray, n_classes: int) -> np.ndarray:
    """
    votes  : (K,) int, label index voted by each teacher
    worlds : (m, K) bool
    returns: (m,) int, plurality label of each world. Ties go to the lowest
             label index (a fixed rule that depends only on the votes).
    """
    onehot = np.eye(n_classes, dtype=np.int64)[votes]      # (K, C)
    counts = worlds.astype(np.int64) @ onehot               # (m, C)
    return counts.argmax(axis=1)                            # argmax picks lowest index on ties


# ---------------------------------------------------------------------------
# PAC noise calibration (Theorem 1 of Xiao & Devadas, on the active subspace)
# ---------------------------------------------------------------------------

def calibrate(posterior: np.ndarray, answers: np.ndarray, n_classes: int,
              b: float, eig_tol: float = 1e-12, eig_floor: float = 1e-9) -> Dict:
    """
    Noise covariance for one release with per-step budget b (nats).

    posterior : (m,) current belief over worlds
    answers   : (m,) label of each world
    returns dict with
        pi       : (C,) posterior mass of each label
        sigma    : (C, C) noise covariance (zero outside the active subspace)
        sigma_pinv : (C, C) pseudo-inverse used for the posterior update
        unanimous: True if every world with positive mass gives the same label
        rank     : dimension of the active subspace
    """
    pi = np.bincount(answers, weights=posterior, minlength=n_classes)
    cov = np.diag(pi) - np.outer(pi, pi)
    eigvals, eigvecs = np.linalg.eigh(cov)
    active = eigvals > eig_tol

    if not active.any():
        zero = np.zeros((n_classes, n_classes))
        return {"pi": pi, "sigma": zero, "sigma_pinv": zero,
                "unanimous": True, "rank": 0}

    # Small positive eigenvalues are floored upward, never truncated to zero.
    lam = np.maximum(eigvals[active], eig_floor)
    U = eigvecs[:, active]
    sqrt_sum = np.sqrt(lam).sum()
    noise_var = np.sqrt(lam) * sqrt_sum / (2.0 * b)          # Theorem 1
    sigma = (U * noise_var) @ U.T
    sigma_pinv = (U / noise_var) @ U.T
    return {"pi": pi, "sigma": sigma, "sigma_pinv": sigma_pinv,
            "unanimous": False, "rank": int(active.sum())}


def release(true_answer: int, calib: Dict, n_classes: int,
            rng: np.random.Generator) -> Dict:
    """
    Noise the realized world's one-hot answer and release only the argmax,
    restricted to labels that some world with positive mass gives.
    """
    y = np.zeros(n_classes)
    y[true_answer] = 1.0
    if calib["unanimous"]:
        return {"R": y, "label": int(true_answer)}
    R = y + rng.multivariate_normal(np.zeros(n_classes), calib["sigma"],
                                    method="eigh")
    support = calib["pi"] > 0
    masked = np.where(support, R, -np.inf)
    return {"R": R, "label": int(masked.argmax())}


def update_posterior(posterior: np.ndarray, answers: np.ndarray, R: np.ndarray,
                     calib: Dict, n_classes: int) -> np.ndarray:
    """Exact Bayes update with the pseudo-inverse (Zhu et al., Algorithm 1)."""
    if calib["unanimous"]:
        return posterior
    Y = np.eye(n_classes)[answers]                 # (m, C)
    diff = R[None, :] - Y                          # (m, C)
    quad = np.einsum("mc,cd,md->m", diff, calib["sigma_pinv"], diff)
    logp = np.log(np.maximum(posterior, 1e-300)) - 0.5 * quad
    logp -= logp.max()
    p = np.exp(logp)
    return p / p.sum()


# ---------------------------------------------------------------------------
# Budget -> attack-success bound
# ---------------------------------------------------------------------------

def _kl_bern(p: float, q: float) -> float:
    def term(a, b):
        return 0.0 if a == 0 else a * math.log(a / b)
    return term(p, q) + term(1 - p, 1 - q)


def success_bound(total_budget: float, prior: float) -> float:
    """
    Largest success rate p >= prior with KL(Bern(p) || Bern(prior)) <= budget.
    prior = 1/2 for membership inference, 1/m for world identification.
    """
    if total_budget <= 0:
        return prior
    if _kl_bern(1.0, prior) <= total_budget:
        return 1.0
    return float(brentq(lambda p: _kl_bern(p, prior) - total_budget,
                        prior, 1.0 - 1e-15))


def budget_for_mia(target: float) -> float:
    """Total budget B (nats) whose membership-inference bound equals target."""
    return _kl_bern(target, 0.5)


# ---------------------------------------------------------------------------
# Session simulation on cached votes
# ---------------------------------------------------------------------------

def run_session(votes: np.ndarray, n_classes: int, worlds: np.ndarray, b: float,
                mode: str, rng: np.random.Generator) -> Dict:
    """
    Simulate one session over all queries.

    votes : (n, K) int teacher votes (one row per query)
    mode  : "fixed"    one secret world for the whole session, posterior tracked
            "resample" a fresh secret world per query, uniform belief each time
                       (also used for the fresh-block layout)
    """
    n, K = votes.shape
    m = worlds.shape[0]
    uniform = np.full(m, 1.0 / m)
    posterior = uniform.copy()
    S = int(rng.integers(m))

    released = np.empty(n, dtype=np.int64)
    unanimous = np.empty(n, dtype=bool)
    sigma_trace = np.zeros(n)

    for j in range(n):
        if mode == "resample":
            S = int(rng.integers(m))
            belief = uniform
        else:
            belief = posterior
        answers = world_answers(votes[j], worlds, n_classes)
        calib = calibrate(belief, answers, n_classes, b)
        out = release(int(answers[S]), calib, n_classes, rng)
        released[j] = out["label"]
        unanimous[j] = calib["unanimous"]
        sigma_trace[j] = float(np.trace(calib["sigma"]))
        if mode == "fixed":
            posterior = update_posterior(posterior, answers, out["R"], calib, n_classes)

    result = {"released": released, "unanimous": unanimous,
              "sigma_trace": sigma_trace, "secret": S}
    if mode == "fixed":
        entropy = -np.sum(posterior * np.log(np.maximum(posterior, 1e-300)))
        result["posterior_entropy"] = float(entropy)
        result["posterior_on_secret"] = float(posterior[S])
    return result


def evaluate(votes: np.ndarray, gold: np.ndarray, n_classes: int, b: float,
             mode: str, n_sessions: int = 20, seed: int = 0,
             max_worlds: int = 4096) -> Dict:
    """
    Run several sessions (different secrets / noise draws) on the same votes
    and report utility, mechanism behaviour and privacy accounting.
    """
    n, K = votes.shape
    worlds = make_worlds(K, max_worlds=max_worlds,
                         rng=np.random.default_rng(seed))
    m = worlds.shape[0]
    rng = np.random.default_rng(seed)

    if mode not in ("fixed", "resample", "fresh"):
        raise ValueError(f"unknown mode {mode}")
    # "fresh" uses a new block per query; within one release it behaves like
    # "resample", but each example is touched by a single release.
    session_mode = "resample" if mode == "fresh" else mode

    accs, unan, entropies = [], [], []
    for _ in range(n_sessions):
        res = run_session(votes, n_classes, worlds, b, session_mode, rng)
        accs.append(float(np.mean(res["released"] == gold)))
        unan.append(float(np.mean(res["unanimous"])))
        if mode == "fixed":
            entropies.append(res["posterior_entropy"])

    # Charged budget: per example, the number of releases that can depend on it.
    charged = n * b if mode in ("fixed", "resample") else b
    out = {
        "mode": mode, "b": b, "K": K, "n_worlds": m, "n_queries": n,
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "unanimity": float(np.mean(unan)),
        "charged_budget": charged,
        "mia_bound": success_bound(charged, 0.5),
        "world_id_bound": success_bound(charged, 1.0 / m),
    }
    if mode == "fixed":
        measured = math.log(m) - float(np.mean(entropies))
        out["measured_leakage"] = measured
        out["measured_over_charged"] = measured / charged if charged > 0 else None
    return out


def nonprivate_reference(votes: np.ndarray, gold: np.ndarray, n_classes: int,
                         max_worlds: int = 4096, seed: int = 0) -> Dict:
    """Accuracy of all-K plurality and of a K/2 world without noise (b = inf)."""
    n, K = votes.shape
    full = np.array([np.bincount(v, minlength=n_classes).argmax() for v in votes])
    worlds = make_worlds(K, max_worlds=max_worlds, rng=np.random.default_rng(seed))
    half_acc = np.mean([
        np.mean(world_answers(votes[j], worlds, n_classes) == gold[j])
        for j in range(n)
    ])
    return {"acc_full_K": float(np.mean(full == gold)),
            "acc_half_K_no_noise": float(half_acc)}

# ---------------------------------------------------------------------------
# Dissent-only accounting with free public fallback
# ---------------------------------------------------------------------------
#
# Whether the worlds agree, and how strongly, is a function of the votes of
# all K teachers and of the current belief over worlds. Neither depends on
# which world is the secret, so decisions based on them cost no budget
# (unanimity indicator: Lemma 2(iii) / Corollary 1 of the PAC generation
# paper; the stop rule is a stopping time of the history).
#
# Per query:
#   1. all worlds agree             -> release that label, charge nothing
#   2. top-label mass  < tau        -> release the public (zero-shot) label,
#                                      charge nothing, private data unused
#   3. budget left (spent + b <= B) -> PAC release with budget b, charge b
#   4. budget exhausted             -> release the public label, charge nothing
#
# Fixed / resample modes: total leakage <= spent <= B, for any number of
# queries. Fresh mode: each block serves one query, so every example is
# touched by at most one release and its leakage is <= b; no global stop.

def run_session_dissent(votes: np.ndarray, public: np.ndarray, n_classes: int,
                        worlds: np.ndarray, B: float, b: float, tau: float,
                        mode: str, rng: np.random.Generator) -> Dict:
    n, K = votes.shape
    m = worlds.shape[0]
    uniform = np.full(m, 1.0 / m)
    posterior = uniform.copy()
    S = int(rng.integers(m))
    spent = 0.0
    n_private = 0
    # Number of private releases the budget allows (counted exactly, no float drift).
    max_private = int(math.floor(B / b + 1e-9)) if b > 0 else 0

    released = np.empty(n, dtype=np.int64)
    kind = np.empty(n, dtype=object)   # unanimous | fallback | private | exhausted

    for j in range(n):
        if mode in ("resample", "fresh"):
            S = int(rng.integers(m))
            belief = uniform
        else:
            belief = posterior
        answers = world_answers(votes[j], worlds, n_classes)
        pi = np.bincount(answers, weights=belief, minlength=n_classes)

        if pi.max() >= 1.0 - 1e-12:
            released[j] = int(pi.argmax())
            kind[j] = "unanimous"
            continue
        if pi.max() < tau:
            released[j] = int(public[j])
            kind[j] = "fallback"
            continue
        if mode != "fresh" and n_private >= max_private:
            released[j] = int(public[j])
            kind[j] = "exhausted"
            continue

        calib = calibrate(belief, answers, n_classes, b)
        out = release(int(answers[S]), calib, n_classes, rng)
        released[j] = out["label"]
        kind[j] = "private"
        n_private += 1
        spent += b
        if mode == "fixed":
            posterior = update_posterior(posterior, answers, out["R"], calib, n_classes)

    result = {"released": released, "kind": kind, "spent": spent}
    if mode == "fixed":
        entropy = -np.sum(posterior * np.log(np.maximum(posterior, 1e-300)))
        result["posterior_entropy"] = float(entropy)
    return result


def evaluate_dissent(votes: np.ndarray, gold: np.ndarray, public: np.ndarray,
                     n_classes: int, B: float, dissent_cap: int, tau: float,
                     mode: str, n_sessions: int = 20, seed: int = 0,
                     max_worlds: int = 4096) -> Dict:
    """
    B           : total budget (nats). For mode "fresh" it is the per-example
                  budget and each private release uses b = B.
    dissent_cap : number of private (dissent) releases the budget is split
                  over, b = B / dissent_cap (ignored for "fresh").
    tau         : fall back to the public label when the top label's mass is
                  below tau (0 disables the fallback).
    public      : (n,) public label per query, e.g. zero-shot LLM answers.
    """
    if mode not in ("fixed", "resample", "fresh"):
        raise ValueError(f"unknown mode {mode}")
    n, K = votes.shape
    worlds = make_worlds(K, max_worlds=max_worlds, rng=np.random.default_rng(seed))
    m = worlds.shape[0]
    rng = np.random.default_rng(seed)
    b = B if mode == "fresh" else B / max(int(dissent_cap), 1)

    accs, spents, entropies = [], [], []
    counts = {"unanimous": [], "fallback": [], "private": [], "exhausted": []}
    for _ in range(n_sessions):
        res = run_session_dissent(votes, public, n_classes, worlds, B, b, tau, mode, rng)
        accs.append(float(np.mean(res["released"] == gold)))
        spents.append(res["spent"])
        for key in counts:
            counts[key].append(float(np.mean(res["kind"] == key)))
        if mode == "fixed":
            entropies.append(res["posterior_entropy"])

    out = {
        "accounting": "dissent", "mode": mode, "B": B, "b": b,
        "dissent_cap": None if mode == "fresh" else int(dissent_cap), "tau": tau,
        "K": K, "n_worlds": m, "n_queries": n,
        "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
        "frac_unanimous": float(np.mean(counts["unanimous"])),
        "frac_fallback": float(np.mean(counts["fallback"])),
        "frac_private": float(np.mean(counts["private"])),
        "frac_exhausted": float(np.mean(counts["exhausted"])),
        "mean_spent": float(np.mean(spents)),
        "mia_bound": success_bound(B, 0.5),
        "world_id_bound": success_bound(B, 1.0 / m),
    }
    if mode == "fixed":
        measured = math.log(m) - float(np.mean(entropies))
        out["measured_leakage"] = measured
        out["measured_over_B"] = measured / B if B > 0 else None
    return out