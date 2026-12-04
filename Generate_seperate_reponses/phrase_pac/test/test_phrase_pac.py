"""
End-to-end smoke test with a tiny word-level mock LM (no torch needed).

The mock "does ICL" by favouring bigrams that appear in its context, so a
teacher whose demos contain "Org001 held its annual meeting on March 15."
predicts " March" after " on" and " 15" after " March".
"""
import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, ROOT)


class MockLM:
    def __init__(self, texts):
        words = set()
        for t in texts:
            words.update(self._split(t))
        self.vocab = sorted(words | {"."})
        self.idx = {w: i for i, w in enumerate(self.vocab)}

    @staticmethod
    def _split(text):
        return [w if w == "." else " " + w for w in re.findall(r"[A-Za-z0-9]+|\.", text)]

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode(self, text):
        return [self.idx[w] for w in self._split(text) if w in self.idx]

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def _next(self, seq):
        V = len(self.vocab)
        logits = np.full(V, -1.0)
        prev = seq[-1]
        for a, b in zip(seq[:-1], seq[1:]):
            if a == prev:
                logits[b] += 3.0
        logits += 0.3 * np.bincount(seq, minlength=V)
        return logits - np.logaddexp.reduce(logits)

    def next_logprobs(self, seqs, batch_size=32):
        return np.stack([self._next(s) for s in seqs])

    def seq_logprobs(self, prompt, conts, batch_size=32):
        out = []
        for c in conts:
            out.append(np.array([self._next(prompt + c[:l])[c[l]] for l in range(len(c))]))
        return out


def test_end_to_end():
    tmp = tempfile.mkdtemp()
    task_path = os.path.join(tmp, "task.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "make_synthetic_field_task.py"),
                    "--out", task_path, "--shared_keys", "8", "--support", "40",
                    "--canary_copies", "1", "5", "--canaries_per_level", "3", "--filler", "60"],
                   check=True, stdout=subprocess.DEVNULL)
    task = json.load(open(task_path))
    lm = MockLM([r["text"] for r in task["records"]] + [q["prefix"] for q in task["queries"]]
                + task["rule_candidates"])

    import run_phrase_pac
    out = os.path.join(tmp, "res.json")
    run_phrase_pac.main(["--task", task_path, "--stage", "all", "--use_rules",
                         "--cache", os.path.join(tmp, "c.pkl"), "--out", out,
                         "--first_k", "20", "--beam", "8", "--max_tokens", "3", "--max_cands", "32",
                         "--mia", "0.55", "--b", "0.001", "--sessions", "300"], lm=lm)
    res = json.load(open(out))
    rows = {r["method"]: r for r in res["rows"]}
    assert res["references"]["covered"] > 0.9
    for r in rows.values():
        assert r["measured_leakage"] <= r["B"] * 1.15 + 1e-12
    assert rows["phrase"]["acc_shared"] >= 0.8, rows["phrase"]
    print("references:", res["references"])
    print("phrase:", {k: rows["phrase"][k] for k in ("acc_shared", "canary_reproduction", "charges_mean")})
    print("token :", {k: rows["token"][k] for k in ("acc_shared", "canary_reproduction", "charges_mean")})


if __name__ == "__main__":
    test_end_to_end()
    print("ok")