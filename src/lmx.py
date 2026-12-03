"""Model-agnostic LM feature extractor for an unknown decoder-only causal LM (Stage 2 safe).

Design rules (from the competition requirements):
  * load model + tokenizer from a directory, never hard-code vocab / ctx / hidden / layer count
  * full model forward (keeps model-specific logit scaling / soft-capping), hidden states pooled by hooks
    on generically discovered decoder blocks (fallback: output_hidden_states)
  * bf16 when supported, else fp16; non-finite outputs -> features NaN (downstream LGB handles NaN)
  * token budget per batch scaled by vocab size; OOM -> split batch; per-process VRAM cap (WDDM spill)
  * deadline-aware: extract() stops early and returns what it has

Returned per file: dict of scalar features + pooled hidden vectors for a few relative depths.
"""
import time, math, zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

DEPTHS = (0.25, 0.5, 0.75, 1.0)  # relative depths of pooled layers


class _StopForward(Exception):
    pass


def is_oom(e):
    """torch.cuda.OutOfMemoryError, or a raw CUDA out-of-memory error (torch.AcceleratorError, e.g. from cuBLAS or a
    kernel loaded on first use), which is not raised as the former."""
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()


def fix_sdpa_gqa(device):
    """transformers passes enable_gqa=True to SDPA whenever the attention mask is None (unpadded batch).
    Only the flash kernel supports that; on GPUs without it (T4/sm75, RTX 50xx with some torch builds) SDPA
    silently falls back to the O(T^2) math kernel: 3-4x slower and far more memory. Time both variants once
    on this device and keep the faster (repeat_kv + efficient/cuDNN kernel when flash is unavailable)."""
    try:
        import transformers.integrations.sdpa_attention as sa
    except Exception:
        return "n/a"
    if device.type != "cuda" or not hasattr(sa, "use_gqa_in_sdpa"):
        return "n/a"
    try:
        dt = torch.float16
        q = torch.randn(4, 8, 1024, 64, device=device, dtype=dt)
        k = torch.randn(4, 2, 1024, 64, device=device, dtype=dt); v = torch.randn_like(k)
        def bench(fn):
            fn(); torch.cuda.synchronize(device); t = time.time()
            for _ in range(5): fn()
            torch.cuda.synchronize(device); return time.time() - t
        t_rep = bench(lambda: F.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), is_causal=True))
        try:
            t_gqa = bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))
        except Exception:
            t_gqa = float("inf")
        if t_rep < t_gqa:
            if not hasattr(sa, "_orig_use_gqa_in_sdpa"):
                sa._orig_use_gqa_in_sdpa = sa.use_gqa_in_sdpa
            sa.use_gqa_in_sdpa = lambda *a, **k: False   # signature differs across transformers versions
            return f"repeat_kv ({t_rep*1000:.1f} vs gqa {t_gqa*1000:.1f} ms)"
        return f"enable_gqa ({t_gqa*1000:.1f} vs repeat {t_rep*1000:.1f} ms)"
    except Exception as e:
        return f"check failed: {e!r}"


def restore_sdpa_gqa():
    try:
        import transformers.integrations.sdpa_attention as sa
        if hasattr(sa, "_orig_use_gqa_in_sdpa"):
            sa.use_gqa_in_sdpa = sa._orig_use_gqa_in_sdpa
    except Exception:
        pass


def _half(vec):
    """Pooled hidden states are kept as fp16 (half the RAM: 54K files x 4 blocks x 4 poolings x d=3072 is 5.3 GB
    instead of 10.6 GB). The probes read them as fp16 anyway; values beyond the fp16 range are clipped. None if the
    fp32 vector is not finite."""
    if not np.all(np.isfinite(vec)):
        return None
    return np.clip(vec, -65000.0, 65000.0).astype(np.float16)


def _find_blocks(model):
    try:
        dec = model.get_decoder()
        if hasattr(dec, "layers") and isinstance(dec.layers, nn.ModuleList):
            return dec.layers
    except Exception:
        pass
    best = None
    for _, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 2:
            if best is None or len(mod) > len(best):
                best = mod
    return best


class LMX:
    def __init__(self, model_dir, device="cuda:0", max_len=2048, tok_budget=8192, mem_frac=None, dtype=None, shard=False,
                 depths=DEPTHS, layers=None, scalars=True, safe=False, pools=("mean",), transitions=False):
        """depths: relative depths of pooled blocks; layers: explicit 1-based block indices (overrides depths);
        scalars=False: embeddings only, forward stops after the deepest pooled block (no logits);
        pools: poolings over the file's tokens per block, any of mean / max / std / first<N> / last<N>. With one pooling the
        pooled array is (blocks, d); with several it is (blocks, pools, d);
        transitions: add per-block transition statistics (tr<block>_<stat>) to the scalar features."""
        self.depths, self.layers_req, self.want_scalars = depths, layers, scalars
        self.pools = tuple(pools)
        self.transitions = transitions
        self._tr_keys = {}
        self.safe = safe            # True: no SDPA patch, eager attention (fallback if the fast path fails)
        self.device = torch.device(device)
        self.shard = shard          # True: spread the model over all visible GPUs (device_map="auto"), inputs on cuda:0
        if mem_frac and self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(mem_frac, self.device)
        if safe:
            restore_sdpa_gqa(); self.sdpa_mode = "safe (eager)"
        else:
            self.sdpa_mode = fix_sdpa_gqa(self.device)
        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        if dtype is None:
            if self.device.type == "cpu":
                dtype = torch.float32
            else:   # native bf16 needs sm80+ (is_bf16_supported() is True on T4 too, via slow emulation)
                dtype = torch.bfloat16 if torch.cuda.get_device_capability(self.device)[0] >= 8 else torch.float16
        self.model_dir = model_dir
        self._load(dtype)
        if self.dtype == torch.float16 and not self._finite_check():
            # fp16 overflow (e.g. models trained in bf16 with large activations): fp32 if it fits, else bf16
            n_bytes = sum(p.numel() for p in self.model.parameters()) * 4
            free = torch.cuda.mem_get_info(self.device)[0] + n_bytes // 2 if self.device.type == "cuda" else n_bytes * 2
            del self.model; torch.cuda.empty_cache()
            self._load(torch.float32 if n_bytes < 0.7 * free else torch.bfloat16)
        self._post_init(max_len, tok_budget)

    def _load(self, dtype):
        self.dtype = dtype
        # transformers >= 4.56 takes `dtype` (torch_dtype deprecated, may be removed in v5); older only `torch_dtype`
        import transformers
        try:
            new_api = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56)
        except Exception:
            new_api = True
        kw = dict(trust_remote_code=True, low_cpu_mem_usage=True, **({"dtype": dtype} if new_api else {"torch_dtype": dtype}))
        # The model is loaded on the CPU and moved to the device, as in the official container (which has no
        # `accelerate`, needed for device_map). device_map is used only to shard a model over several GPUs: with it,
        # transformers (>= 4.50) first reserves one block of GPU memory the size of the model and puts every weight in
        # it, and a few small buffers placed in the same block later keep all of it reserved after the model is deleted
        # (5.6 GB with StarCoder2-3B, which left the fine-tuning stage too little memory).
        import importlib.util
        if importlib.util.find_spec("accelerate") is None:
            self.shard = False          # sharding is then not possible, one GPU is used
        if self.shard:
            kw["device_map"] = "auto"
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, attn_implementation="eager" if self.safe else "sdpa", **kw)
        except Exception as e:
            if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                raise
            self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, **kw)
        if not self.shard:
            self.model = self.model.to(self.device)
        self.model.eval()
        p = next(self.model.parameters())
        if p.is_floating_point() and p.dtype != dtype:     # dtype kwarg ignored by this transformers version
            self.model = self.model.to(dtype)

    @torch.inference_mode()
    def _finite_check(self):
        """Forward a few realistic snippets; False if logits / last hidden state are non-finite."""
        snippets = ["package main\n\nimport \"fmt\"\n\nfunc main() {\n\tfmt.Println(\"hello\")\n}\n" * 8,
                    "import os\nimport sys\n\n\ndef main(argv):\n    for a in argv:\n        print(os.path.abspath(a))\n" * 8]
        try:
            for s in snippets:
                ids = self.tok(s, add_special_tokens=False, return_tensors="pt")["input_ids"][:, :512].to(self.device)
                out = self.model(input_ids=ids, output_hidden_states=True, use_cache=False)
                if not (torch.isfinite(out.logits).all() and torch.isfinite(out.hidden_states[-1]).all()):
                    return False
        except Exception:
            return True   # do not switch dtype because of an unrelated failure
        return True

    def _post_init(self, max_len, tok_budget):
        cfg = self.model.config
        ctx = None
        for k in ("max_position_embeddings", "n_positions", "seq_length", "max_seq_len", "max_sequence_length"):
            v = getattr(cfg, k, None) or getattr(getattr(cfg, "text_config", cfg), k, None)
            if isinstance(v, int) and v > 0:
                ctx = v; break
        self.max_len = min(max_len, ctx) if ctx else max_len
        self.vocab = self.model.get_output_embeddings().weight.shape[0] if self.model.get_output_embeddings() is not None else len(self.tok)
        # logits memory: tokens * vocab * 4 bytes (fp32 log-softmax) must stay ~<= 2.5 GB
        self.tok_budget = int(max(self.max_len, min(tok_budget, 2.5e9 / (self.vocab * 4))))
        self.prefix = [t for t in [self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id] if t is not None]
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else (self.tok.eos_token_id or 0)
        blocks = _find_blocks(self.model)
        self.n_layers = len(blocks) if blocks is not None else None
        if not self.n_layers:
            self.keep = []
        elif self.layers_req:
            self.keep = sorted(set(min(self.n_layers, max(1, int(k))) for k in self.layers_req))
        else:
            self.keep = sorted(set(max(1, int(round(d * self.n_layers))) for d in self.depths))
        self._ctx = {}
        self._hooks = []
        if blocks is not None:
            if self.transitions and self.want_scalars:
                for i, b in enumerate(blocks):
                    self._hooks.append(b.register_forward_hook(self._make_trans_hook(i), with_kwargs=True))
            for k in self.keep:
                self._hooks.append(blocks[k - 1].register_forward_hook(self._make_hook(k)))
            if not self.want_scalars:   # registered last -> runs after the pooling hook of that block
                self._hooks.append(blocks[max(self.keep) - 1].register_forward_hook(self._stop_hook))
        elif not self.want_scalars:
            self.want_scalars = True    # cannot find blocks -> fall back to full forward
        self.d_model = None

    @staticmethod
    def _stop_hook(mod, inp, out):
        raise _StopForward()

    TRANS_STATS = ("rel_mean", "rel_std", "cos_mean", "cos_std", "rel_max", "cos_min")

    def _make_trans_hook(self, i):
        """Layer-transition statistics of block i (cf. memTrace, Makhija et al. 2025): per token, the size of the
        block's update relative to its input, ||out - in|| / ||in||, and cos(out, in); aggregated over the file's tokens
        into mean / std / max (relative update) and mean / std / min (cosine)."""
        def hook(mod, args, kwargs, out):
            x = args[0] if args else kwargs.get("hidden_states")
            h = out[0] if isinstance(out, (tuple, list)) else out
            if x is None or not torch.is_tensor(x) or x.shape != h.shape:
                return
            mf = self._ctx["mf"].to(h.device)[..., 0]; den = self._ctx["den"].to(h.device)[:, 0]
            xf, hf = x.float(), h.float()
            rel = (hf - xf).norm(dim=-1) / xf.norm(dim=-1).clamp(min=1e-6)
            cos = F.cosine_similarity(hf, xf, dim=-1)
            del xf, hf
            res = []
            for v in (rel, cos):
                mean = (v * mf).sum(1) / den
                res += [mean, (((v - mean[:, None]) ** 2) * mf).sum(1).div(den).sqrt()]
            res.append(rel.masked_fill(mf == 0, float("-inf")).amax(1))
            res.append(cos.masked_fill(mf == 0, float("inf")).amin(1))
            self._ctx["trans"][i] = torch.stack(res, 1)
        return hook

    def _make_hook(self, k):
        def hook(mod, inp, out):
            h = (out[0] if isinstance(out, (tuple, list)) else out).float()
            mf = self._ctx["mf"].to(h.device); den = self._ctx["den"].to(h.device)
            mean = (h * mf).sum(1) / den
            if self.pools == ("mean",):
                self._ctx["pool"][k] = mean; return
            res = []
            for p in self.pools:
                if p == "mean":
                    res.append(mean)
                elif p == "max":
                    res.append(h.masked_fill(mf == 0, float("-inf")).amax(1))
                elif p == "std":
                    res.append((((h - mean[:, None, :]) ** 2) * mf).sum(1).div(den).sqrt())
                elif p.startswith("first") and p[5:].isdigit():      # mean of the first N content tokens
                    mN = (mf[..., 0] * (torch.cumsum(mf[..., 0], 1) <= int(p[5:]))).unsqueeze(-1)
                    res.append((h * mN).sum(1) / mN.sum(1).clamp(min=1))
                elif p.startswith("last") and p[4:].isdigit():       # mean of the last N content tokens
                    rc = torch.cumsum(mf[..., 0].flip(1), 1).flip(1)
                    mN = (mf[..., 0] * (rc <= int(p[4:]))).unsqueeze(-1)
                    res.append((h * mN).sum(1) / mN.sum(1).clamp(min=1))
                else:
                    raise ValueError(f"unknown pooling {p}")
            self._ctx["pool"][k] = torch.stack(res, 1)
        return hook

    def encode(self, text):
        text = text[: self.max_len * 24]
        ids = self.tok(text, add_special_tokens=False, truncation=True, max_length=self.max_len - len(self.prefix))["input_ids"]
        return self.prefix + ids

    @staticmethod
    def _scalars(lp, ent, mkpp, rank, text, truncated):
        n = len(lp); f = {"n_tok": n}
        if n == 0 or not np.all(np.isfinite(lp)):
            return f
        nll = -lp; s = np.sort(lp); sm = np.sort(mkpp)
        f["loss"] = nll.mean()
        for k in (5, 10, 20):
            m = max(1, int(n * k / 100)); f[f"mink{k}"] = -s[:m].mean()
        for k in (10, 20, 50):
            m = max(1, int(n * k / 100)); f[f"minkpp{k}"] = sm[:m].mean()
        f["mkpp_mean"] = mkpp.mean(); f["ent_mean"] = ent.mean()
        f["loss_minus_ent"] = (nll - ent).mean(); f["loss_over_ent"] = nll.mean() / (ent.mean() + 1e-6)
        f["top1"] = (rank == 0).mean(); f["top5"] = (rank < 5).mean()
        f["loss_first128"] = nll[:128].mean(); f["loss_std"] = nll.std()
        approx = len(text) if not truncated else int(n * 3.4)
        f["zlib_ratio"] = nll.sum() / max(1, len(zlib.compress(text[:approx].encode("utf-8", "ignore"))))
        return f

    @torch.inference_mode()
    def _run(self, batch_ids, texts, out):
        lens = [len(x) for x in batch_ids]; T = max(lens)
        inp = torch.full((len(batch_ids), T), self.pad, dtype=torch.long)
        att = torch.zeros((len(batch_ids), T), dtype=torch.long)
        for r, x in enumerate(batch_ids):
            inp[r, :len(x)] = torch.tensor(x); att[r, :len(x)] = 1
        inp, att = inp.to(self.device), att.to(self.device)
        m = att.clone()
        if self.prefix:
            m[:, 0] = 0
        self._ctx = {"mf": m.unsqueeze(-1).float(), "den": m.sum(1, keepdim=True).clamp(min=1).float(), "pool": {},
                     "trans": {}}
        try:
            logits = self.model(input_ids=inp, attention_mask=att, use_cache=False).logits
        except _StopForward:
            logits = None
        pooled = {k: v.cpu().numpy() for k, v in self._ctx["pool"].items()}
        trans = {i: v.cpu().numpy() for i, v in self._ctx["trans"].items()}
        for r, x in enumerate(batch_ids):
            n = lens[r]
            if n < 2:
                out.append(({"n_tok": 0}, None)); continue
            if logits is None:
                vec = _half(np.stack([pooled[k][r] for k in self.keep]))
                out.append(({"n_tok": n - len(self.prefix)}, vec)); continue
            arr = self._token_stats(logits[r], inp[r], n)
            f = self._scalars(*arr, texts[r], truncated=(n >= self.max_len))
            for i, t in trans.items():
                if np.all(np.isfinite(t[r])):
                    keys = self._tr_keys.setdefault(i, [f"tr{i:02d}_{s}" for s in self.TRANS_STATS])   # shared key strings
                    f.update(zip(keys, t[r].tolist()))
            vec = _half(np.stack([pooled[k][r] for k in self.keep])) if pooled else None
            out.append((f, vec))
        del logits

    def _token_stats(self, lg_row, ids_row, n):
        """Per-token logprob / entropy / Min-K%++ z / rank in token chunks, so fp32 temporaries stay ~160 MB
        whatever the vocabulary size (avoids OOM-driven batch splitting / truncation)."""
        chunk = max(32, int(4e7 / max(1, lg_row.shape[-1])))
        parts = []
        for s in range(0, n - 1, chunk):
            e = min(n - 1, s + chunk)
            lg = lg_row[s:e].float(); tgt = ids_row[s + 1:e + 1].to(lg.device)
            lsm = lg - torch.logsumexp(lg, -1, keepdim=True)
            lp = lsm.gather(-1, tgt[:, None])[:, 0]
            p = lsm.exp()
            mu = (p * lsm).sum(-1)
            var = ((p * lsm.pow(2)).sum(-1) - mu.pow(2)).clamp(min=1e-6)
            rank = (lg > lg.gather(-1, tgt[:, None])).sum(-1)
            parts.append(torch.stack([lp, -mu, (lp - mu) / var.sqrt(), rank.float()]))
            del lg, lsm, p
        a = torch.cat(parts, 1).double().cpu().numpy()
        return a[0], a[1], a[2], a[3]

    def extract(self, texts, deadline=None, progress_every=500):
        """Returns list of (scalar_dict, pooled[len(keep), d] or None), possibly shorter than texts if deadline hits."""
        enc = [self.encode(t) for t in texts]
        order = np.argsort([-len(e) for e in enc])
        res = [None] * len(texts); i = 0; done = 0; t0 = time.time()
        while i < len(order):
            if deadline and time.time() > deadline:
                break
            L = len(enc[order[i]]); bs = max(1, self.tok_budget // max(L, 1))
            idx = order[i:i + bs]; i += bs
            self._safe(idx, enc, texts, res)
            done += len(idx)
            if progress_every and done // progress_every != (done - len(idx)) // progress_every:
                print(f"  [lmx] {done}/{len(texts)} files, {time.time()-t0:.0f}s", flush=True)
        return res

    def _safe(self, idx, enc, texts, res):
        try:
            out = []
            self._run([enc[j] for j in idx], [texts[j] for j in idx], out)
            for j, o in zip(idx, out):
                res[j] = o
        except RuntimeError as e:
            if not is_oom(e):
                raise
            self._ctx = {}; torch.cuda.empty_cache()
            if len(idx) == 1:
                # last resort: halve the sequence (changes this file's features -> logged)
                self.n_truncated = getattr(self, "n_truncated", 0) + 1
                if self.n_truncated <= 5:
                    print(f"  [lmx] OOM on a single {len(enc[idx[0]])}-token file -> halving it", flush=True)
                enc[idx[0]] = enc[idx[0]][: max(2, len(enc[idx[0]]) // 2)]
                return self._safe(idx, enc, texts, res)
            h = len(idx) // 2
            self._safe(idx[:h], enc, texts, res); self._safe(idx[h:], enc, texts, res)
