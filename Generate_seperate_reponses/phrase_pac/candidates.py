"""
Public candidate set for one field.

Candidates come only from the public model (prompt without private demos)
plus an optional public rule list, so the candidate set is independent of the
secret world. Each candidate is stored as token ids followed by the field's
end token, so its score is the probability of the *closed* phrase and
candidates of different lengths are comparable.
"""
from typing import Dict, List, Optional

import numpy as np


def build_candidates(lm, public_prompt: List[int], end_id: int, first_k: int = 200,
                     beam: int = 32, max_tokens: int = 6, max_cands: int = 64,
                     rule_cands: Optional[List[str]] = None,
                     max_rule_cands: Optional[int] = None) -> List[Dict]:
    """
    Public beam search. Layer 1 keeps the public top-`first_k` tokens; deeper
    layers keep the best `beam` partial paths by cumulative public log-prob.
    A path completes when the end token is appended; its score includes
    log p(end). Keeps the best `max_cands` tree candidates plus up to
    `max_rule_cands` (default: all) public rule candidates, merged and sorted
    by public score (best first). Each candidate is
    {"ids": [...], "text": str, "public_score": float, "source": "tree" | "rule"}.
    """
    done = {}

    def add(ids, score, source):
        text = lm.decode(ids).strip()
        if not text:
            return
        if text not in done or done[text]["public_score"] < score:
            done[text] = {"ids": list(ids), "text": text, "public_score": float(score),
                          "source": source}

    lp0 = lm.next_logprobs([public_prompt])[0]
    order = [t for t in np.argsort(-lp0) if t != end_id][:first_k]
    beams = [([int(t)], float(lp0[t])) for t in order]

    for depth in range(1, max_tokens + 1):
        if not beams:
            break
        lps = lm.next_logprobs([public_prompt + ids for ids, _ in beams])
        expansions = []
        for (ids, score), lp in zip(beams, lps):
            add(ids, score + lp[end_id], "tree")
            if depth == max_tokens:
                continue
            for t in np.argsort(-lp)[:beam + 1]:
                if t != end_id:
                    expansions.append((ids + [int(t)], score + float(lp[t])))
        expansions.sort(key=lambda x: -x[1])
        beams = expansions[:beam]

    tree = sorted(done.values(), key=lambda d: -d["public_score"])[:max_cands]
    merged = {c["text"]: c for c in tree}

    if rule_cands:
        conts = [lm.encode(" " + c.strip()) + [end_id] for c in rule_cands]
        scored = []
        for c, lp in zip(conts, lm.seq_logprobs(public_prompt, conts)):
            text = lm.decode(c[:-1]).strip()
            if text:
                scored.append({"ids": c[:-1], "text": text, "public_score": float(lp.sum()),
                               "source": "rule"})
        scored.sort(key=lambda d: -d["public_score"])
        for c in scored[:max_rule_cands]:
            if c["text"] not in merged:
                merged[c["text"]] = c

    return sorted(merged.values(), key=lambda d: -d["public_score"])


def normalize(text: str) -> str:
    return " ".join(text.lower().strip().rstrip(".,;:!").split())


# ---------------------------------------------------------------------------
# Trie over candidates, used by the per-token baseline
# ---------------------------------------------------------------------------

def build_trie(cand_ids: List[List[int]]) -> Dict:
    """
    Node key = tuple(prefix ids). Each node maps next token -> list of
    (candidate index, position) pairs passing through it. Sequences include
    the end token, so reaching the end token finishes a candidate.
    """
    trie = {}
    for c, seq in enumerate(cand_ids):
        for pos, t in enumerate(seq):
            node = tuple(seq[:pos])
            trie.setdefault(node, {}).setdefault(t, []).append((c, pos))
    return trie