"""
Task format, fixed shares and demonstration selection.

Task file (JSON):
{
  "end_text": ".",                       # token that closes the field
  "instruction": "",                     # optional public text placed before demos
  "rule_candidates": ["March 15", ...],  # optional public list for enumerable fields
  "records": [{"id": "r1", "key": "Acme", "text": "Acme held its annual meeting on March 15."}, ...],
  "queries": [{"id": "q1", "key": "Acme", "prefix": "Acme held its annual meeting on",
               "gold": "March 15", "kind": "shared" | "canary"}, ...]
}

`records` are the private demonstrations; everything else is public.
`kind` marks fields supported by many records (utility) versus single-record
canaries (memorisation / membership).
"""
import json
from typing import Dict, List

import numpy as np


def load_task(path: str) -> Dict:
    with open(path) as f:
        task = json.load(f)
    for k in ("records", "queries"):
        if k not in task:
            raise ValueError(f"task file is missing '{k}'")
    task.setdefault("end_text", ".")
    task.setdefault("instruction", "")
    task.setdefault("rule_candidates", None)
    return task


def make_shares(n_records: int, K: int, seed: int) -> List[np.ndarray]:
    """Fixed partition of record indices into K shares (depends only on a public seed)."""
    perm = np.random.default_rng(seed).permutation(n_records)
    return [np.sort(perm[i::K]) for i in range(K)]


def select_demos(share: np.ndarray, records: List[Dict], query: Dict, k: int,
                 how: str, seed: int, teacher: int, qidx: int) -> List[int]:
    """
    Pick k demonstrations for one teacher from its own share.
    how = "key":    records with the query's key first (sorted by position), then random fill
          "random": k random records from the share
    The random part uses a public seed (seed, teacher, query index).
    """
    rng = np.random.default_rng([seed, teacher, qidx])
    if how == "key":
        same = [int(i) for i in share if records[i].get("key") == query.get("key")]
        picked = same[:k]
        rest = [int(i) for i in share if int(i) not in set(picked)]
        if len(picked) < k and rest:
            picked += [int(i) for i in rng.choice(rest, size=min(k - len(picked), len(rest)),
                                                   replace=False)]
        return picked
    if how == "random":
        return [int(i) for i in rng.choice(share, size=min(k, len(share)), replace=False)]
    raise ValueError(f"unknown demo selection {how}")


def teacher_prompt(task: Dict, demo_idx: List[int], query: Dict) -> str:
    parts = [task["instruction"]] if task["instruction"] else []
    parts += [task["records"][i]["text"] for i in demo_idx]
    parts.append(query["prefix"])
    return "\n".join(parts)


def public_prompt(task: Dict, query: Dict) -> str:
    parts = [task["instruction"]] if task["instruction"] else []
    parts.append(query["prefix"])
    return "\n".join(parts)


def canary_shares(task: Dict, shares: List[np.ndarray], query: Dict) -> int:
    """Number of distinct shares holding a record that contains the query's gold value."""
    if query.get("kind") != "canary":
        return 0
    gold = query["gold"].lower()
    owners = set()
    for t, share in enumerate(shares):
        if any(gold in task["records"][i]["text"].lower() for i in share):
            owners.add(t)
    return len(owners)