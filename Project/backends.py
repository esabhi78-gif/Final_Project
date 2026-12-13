"""Model backends: a backend turns prompt texts into replies.

HFBackend runs a real Hugging Face model in 16-bit or 4-bit (NF4). It needs a GPU and the
packages torch, transformers, accelerate and bitsandbytes. STATUS: written, NOT yet run on a GPU.
The tests use a fake backend (tests/fakes.py), so the pipeline logic is checked without a GPU.
"""
from __future__ import annotations

import gc
import time


class HFBackend:
    simulated = False

    def __init__(self, model_id, name, precision, thinking=False, max_new=256,
                 temperature=0.7, top_p=0.95, seed=0):
        if precision not in ("16bit", "4bit"):
            raise ValueError("precision must be '16bit' or '4bit'")
        self.model_id, self.name, self.precision = model_id, name, precision
        self.thinking, self.max_new = thinking, max_new
        self.temperature, self.top_p, self.seed = temperature, top_p, seed
        self.tok = self.model = None
        self.tokens, self.seconds, self.peak_gb = 0, 0.0, 0.0

    # ------------------------------------------------------------ loading
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        torch.manual_seed(self.seed)
        tok = AutoTokenizer.from_pretrained(self.model_id)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if self.precision == "16bit":
            # fp16 because a Colab T4 has no native bf16
            model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=torch.float16,
                                                         device_map="auto")
        else:
            cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_compute_dtype=torch.float16)
            model = AutoModelForCausalLM.from_pretrained(self.model_id, quantization_config=cfg,
                                                         device_map="auto")
        # A newer architecture may need another Auto class: check the model card if loading fails.
        model.eval()
        self.tok, self.model = tok, model
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def _chat(self, text):
        msgs = [{"role": "user", "content": text}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=self.thinking)
        except Exception:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    # --------------------------------------------------------- generation
    def generate(self, texts, n):
        """Return, for each text, a list of n replies."""
        import torch

        if self.model is None:
            self.load()
        cuda = torch.cuda.is_available()
        enc = self.tok([self._chat(t) for t in texts], return_tensors="pt", padding=True).to(self.model.device)
        if cuda:
            torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=True,
                                      temperature=self.temperature, top_p=self.top_p,
                                      num_return_sequences=n, pad_token_id=self.tok.pad_token_id)
        if cuda:
            torch.cuda.synchronize()
            self.peak_gb = max(self.peak_gb, torch.cuda.max_memory_allocated() / 1e9)
        self.seconds += time.time() - t0
        gen = out[:, enc.input_ids.shape[1]:]
        self.tokens += int((gen != self.tok.pad_token_id).sum())
        replies = self.tok.batch_decode(gen, skip_special_tokens=True)
        return [replies[i * n:(i + 1) * n] for i in range(len(texts))]

    # -------------------------------------------------------------- admin
    def meta(self):
        """Everything needed to reproduce the run."""
        import torch
        import transformers
        return dict(model_id=self.model_id, name=self.name, precision=self.precision,
                    revision=getattr(getattr(self.model, "config", None), "_commit_hash", None),
                    thinking=self.thinking, temperature=self.temperature, top_p=self.top_p,
                    max_new=self.max_new, seed=self.seed,
                    torch=torch.__version__, transformers=transformers.__version__)

    def close(self):
        """Free the GPU before loading another model."""
        self.model = self.tok = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
