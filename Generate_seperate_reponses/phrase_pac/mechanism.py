"""
PAC release on combinatorial worlds, for whole phrases and for tokens.

Worlds are all K/2-subsets of the K teachers. A world's vote is the plurality
of its teachers' votes; ties go to the option with the best public rank
(options are always ordered by public score, best first, so argmax's
lowest-index rule implements this). Noise is calibrated to the posterior
covariance of the world votes (Theorem 1 of PAC Privacy, on the active
subspace). A release is charged only when the worlds disagree; when the
budget is spent the public choice is released.

The PAC primitives are loaded from the classification module
(mutltiple_choice/src/prompting/pac_worlds.py) so both tasks share one
implementation.
"""
import importlib.util
import math
import os
from typing import Dict

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_pw_path = os.path.join(_here, "..", "mutltiple_choice", "src", "prompting", "pac_worlds.py")
_spec = importlib.util.spec_from_file_location("pac_worlds", _pw_path)
pw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pw)

make_worlds = pw.make_worlds
budget_for_mia = pw.budget_for_mia
success_bound = pw.success_bound


class Session:
    """One persistent secret world and its posterior, shared by all fields."""

    def __init__(self, worlds: np.ndarray, B: float, b: float, rng: np.random.Generator):
        self.worlds = worlds
        self.m = worlds.shape[0]
        self.post = np.full(self.m, 1.0 / self.m)
        self.S = int(rng.integers(self.m))
        self.B, self.b, self.rng = B, b, rng
        self.max_private = int(math.floor(B / b + 1e-9)) if b > 0 else 0
        self.n_private = 0
        self.stats = {"releases": 0, "unanimous": 0, "private": 0, "exhausted": 0}

    def release(self, teacher_votes: np.ndarray, n_opts: int) -> int:
        """
        teacher_votes: (K,) option indices. Returns the released option index.

        World votes can only take values that some teacher voted for, so the
        computation runs on that small support (at most K options) instead of
        all candidates. Noise is zero outside the support anyway, and the
        compact indices keep the public order, so ties still go to the public
        favourite. This is the distinct-vote reduction of the PAC generation
        paper (calibration on the active subspace).
        """
        self.stats["releases"] += 1
        support = np.unique(teacher_votes)            # sorted = public order
        compact = np.searchsorted(support, teacher_votes)
        a = len(support)
        answers = pw.world_answers(compact, self.worlds, a)
        pi = np.bincount(answers, weights=self.post, minlength=a)
        if pi.max() >= 1.0 - 1e-12:
            self.stats["unanimous"] += 1
            return int(support[pi.argmax()])
        if self.n_private >= self.max_private:
            self.stats["exhausted"] += 1
            return 0                                  # public best option
        calib = pw.calibrate(self.post, answers, a, self.b)
        out = pw.release(int(answers[self.S]), calib, a, self.rng)
        self.post = pw.update_posterior(self.post, answers, out["R"], calib, a)
        self.n_private += 1
        self.stats["private"] += 1
        return int(support[out["label"]])

    def leakage(self) -> float:
        ent = -np.sum(self.post * np.log(np.maximum(self.post, 1e-300)))
        return math.log(self.m) - float(ent)


def phrase_votes(scores: np.ndarray, public_scores: np.ndarray, length_norm: bool,
                 lengths: np.ndarray) -> np.ndarray:
    """
    scores: (K, M) teacher log-probabilities of each closed candidate.
    Candidates are already sorted by public score, so argmax breaks ties
    toward the public favourite.
    """
    s = scores / lengths[None, :] if length_norm else scores
    return s.argmax(axis=1)


def run_phrase_field(sess: Session, field: Dict, length_norm: bool) -> int:
    votes = phrase_votes(field["teacher_scores"], field["public_scores"], length_norm,
                         field["lengths"])
    return sess.release(votes, len(field["texts"]))


def run_token_field(sess: Session, field: Dict, end_id: int) -> int:
    """
    Constrained per-token decoding on the candidate trie. At each node the
    options are the children, ordered by public next-token log-prob; each
    teacher votes for its most likely child (log-probs come from the same
    teacher-forcing cache). Returns the index of the finished candidate.
    """
    trie, tok_lp, pub_lp = field["trie"], field["teacher_token_lp"], field["public_token_lp"]
    node = ()
    for _ in range(64):
        children = trie[node]
        toks = list(children)
        pub = np.array([pub_lp[children[t][0][0]][children[t][0][1]] for t in toks])
        order = np.argsort(-pub, kind="stable")
        toks = [toks[i] for i in order]
        if len(toks) == 1:
            choice = 0
        else:
            K = len(tok_lp)
            teacher_scores = np.array([[tok_lp[k][children[t][0][0]][children[t][0][1]]
                                        for t in toks] for k in range(K)])
            choice = sess.release(teacher_scores.argmax(axis=1), len(toks))
        t = toks[choice]
        if t == end_id:
            return children[t][0][0]
        node = node + (t,)
    raise RuntimeError("trie walk did not terminate")