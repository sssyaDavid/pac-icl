"""
Hugging Face causal-LM wrapper exposing exactly what the experiment needs.

Every model used here must expose next-token log-probabilities, which Ollama
does not; this wrapper is therefore separate from the Ollama-based scripts.
The same wrapper serves the public model (prompt without private demos) and
the teachers (prompt with private demos), so public and private share one
tokenizer, which the per-token baseline requires.
"""
from typing import List

import numpy as np


class HFLM:
    def __init__(self, model_name: str = "gpt2", device: str = None, dtype: str = "auto"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        torch_dtype = (torch.float16 if (dtype == "auto" and self.device == "cuda")
                       else torch.float32)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)
        self.model.to(self.device).eval()
        self.max_len = getattr(self.model.config, "n_positions", None) or \
            getattr(self.model.config, "max_position_embeddings", 2048)

    # -- tokenizer ----------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.tok)

    def encode(self, text: str) -> List[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids: List[int]) -> str:
        return self.tok.decode(ids)

    # -- scoring ------------------------------------------------------------
    def _forward(self, seqs: List[List[int]]):
        torch = self.torch
        L = max(len(s) for s in seqs)
        if L > self.max_len:
            raise ValueError(f"sequence of length {L} exceeds model context {self.max_len}")
        pad = self.tok.pad_token_id
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s)
            att[r, :len(s)] = 1
        with torch.no_grad():
            out = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device))
        return torch.log_softmax(out.logits.float(), dim=-1)

    def next_logprobs(self, seqs: List[List[int]], batch_size: int = 32) -> np.ndarray:
        """(B, V) next-token log-probabilities after each sequence."""
        rows = []
        for i in range(0, len(seqs), batch_size):
            chunk = seqs[i:i + batch_size]
            lp = self._forward(chunk)
            for r, s in enumerate(chunk):
                rows.append(lp[r, len(s) - 1].cpu().numpy())
        return np.stack(rows)

    def seq_logprobs(self, prompt: List[int], conts: List[List[int]],
                     batch_size: int = 32) -> List[np.ndarray]:
        """Per-token log p(cont_l | prompt, cont_<l) for each continuation (teacher forcing)."""
        out = []
        for i in range(0, len(conts), batch_size):
            chunk = conts[i:i + batch_size]
            lp = self._forward([prompt + c for c in chunk])
            for r, c in enumerate(chunk):
                pos = np.arange(len(prompt) - 1, len(prompt) - 1 + len(c))
                out.append(lp[r, pos, c].cpu().numpy())
        return out