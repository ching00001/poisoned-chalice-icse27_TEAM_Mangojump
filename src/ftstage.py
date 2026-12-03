"""Fine-tuning stage (PC_FT=1, on in the submission notebook): fine-tune the target model as a membership classifier on
the labeled reference files. The organizers' 2026-11-20 rule update allows "fine-tuning the target model on train.csv
labels"; every score still comes from the target model.

LoRA adapters (own implementation: the official container has no peft) on the linear layers of the blocks up to a
relative depth; later blocks are dropped and a head reads the masked mean of that block's output. Same recipe as
experiments/finetune.py run A2 (the 49K cross-fitting test, features/finetune/sc2-3b-cf49_*).
pipeline.finetune_crossfit (PC_FT=1) trains one classifier per fold of a two-fold split, each in a child process
(run_fold_job); its out-of-fold scores are one more stacker feature (MLP_ft), kept only if they raise the stacker's
out-of-fold objective. pipeline.finetune_stage
(PC_FT=mix, not used) instead rank-averages one classifier with the stacker, weighted by pick_weight on a holdout.
"""
import gc, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# transformers 5.x reads checkpoint tensors with 4 threads; the second load of a model in one process crashed there
# (access violation, Windows, transformers 5.15.1) and this stage loads the target once per fold -> sequential loading
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")


def _is_conv1d(m):
    """GPT-2-style transformers.pytorch_utils.Conv1D: a linear layer with its weight stored as (in, out)."""
    return type(m).__name__ == "Conv1D" and getattr(m, "weight", None) is not None and m.weight.dim() == 2


class LoRALinear(nn.Module):
    """y = W x + (alpha / r) * B A x, with W frozen; A, B in fp32 (B starts at zero, so training starts from W).
    The base is an nn.Linear or a GPT-2-style Conv1D."""

    def __init__(self, base, r, alpha):
        super().__init__()
        self.base = base
        n_in, n_out = (base.weight.shape[0], base.weight.shape[1]) if _is_conv1d(base) else (base.in_features, base.out_features)
        self.A = nn.Parameter(torch.empty(r, n_in, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(n_out, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.t()) @ self.B.t() * self.scale).to(x.dtype)


def add_lora(module, r, alpha):
    n = 0
    for _, sub in list(module.named_modules()):
        for cname, child in list(sub.named_children()):
            if isinstance(child, nn.Linear) or _is_conv1d(child):
                setattr(sub, cname, LoRALinear(child, r, alpha)); n += 1
    return n


def _parent_of(model, target):
    for _, mod in model.named_modules():
        for cname, child in mod.named_children():
            if child is target:
                return mod, cname
    raise RuntimeError("block list not found")


def _batches(lengths, budget, rng=None):
    """Length-sorted batches with at most `budget` padded tokens; batch order shuffled when rng is given."""
    order = np.argsort(lengths, kind="stable")
    res, cur, cur_max = [], [], 0
    for i in order:
        L = lengths[i]
        if cur and max(cur_max, L) * (len(cur) + 1) > budget:
            res.append(cur); cur, cur_max = [], 0
        cur.append(int(i)); cur_max = max(cur_max, L)
    if cur:
        res.append(cur)
    if rng is not None:
        rng.shuffle(res)
    return res


def mix_objective(y, s, fprs=(0.005, 0.01, 0.02)):
    """About the competition score: AUC + 0.75 x TPR at low FPR. The TPR is averaged over 0.5% / 1% / 2% FPR because
    on a few thousand held-out files the 1% threshold rests on a handful of non-members."""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int); s = np.asarray(s, float)
    tpr = np.mean([(s[y == 1] > np.quantile(s[y == 0], 1 - f)).mean() for f in fprs])
    return float(roc_auc_score(y, s) + 0.75 * tpr)


def pick_weight(stack_scores, ft_scores, y, grid=np.round(np.arange(0, 1.01, 0.1), 2), n_boot=200, seed=0):
    """Rank-average weight of the fine-tuned classifier on held-out files, by mix_objective with the one-standard-error
    rule: the smallest weight whose objective is within one bootstrap standard error of the best weight's. (The plain
    argmax over 11 noisy estimates favours w > 0: a chance-level score got w = 0.1 on 2,000 held-out files and lowered
    the validation score.) Returns (weight, objective per weight on the full holdout)."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(int)
    a, b = rankdata(stack_scores) / len(y), rankdata(ft_scores) / len(y)
    mixes = [(1 - w) * a + w * b for w in grid]
    objs = np.array([mix_objective(y, s) for s in mixes])
    rng = np.random.RandomState(seed)
    boot = np.zeros((n_boot, len(grid)))
    for i in range(n_boot):
        idx = rng.randint(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boot[i] = [mix_objective(y[idx], s[idx]) for s in mixes]
    best = int(np.argmax(objs))
    se = (boot[:, [best]] - boot).std(0)                   # paired: SE of obj(best) - obj(w)
    ok = [j for j in range(len(grid)) if objs[best] - objs[j] <= se[j]]
    return float(grid[min(ok)]), list(objs)


def load_without_dropout(model_dir, dtype, **kw):
    """Load the model with every dropout probability in its config set to 0. Fine-tuning runs in train mode (needed
    for gradient checkpointing), and models such as StarCoder2 (attention / residual / embedding dropout 0.1) would
    otherwise train on noisy features and be scored on clean ones."""
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)

    def zero(c, seen=()):
        for k, v in list(vars(c).items()):
            if "dropout" in k.lower() and isinstance(v, (int, float)) and not isinstance(v, bool):
                setattr(c, k, 0.0)
            elif hasattr(v, "to_dict") and v is not c and id(v) not in seen:      # nested configs (text_config, ...)
                zero(v, seen + (id(c),))
    zero(cfg)
    import transformers
    try:        # transformers >= 4.56 takes `dtype`; older versions only `torch_dtype`
        new_api = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 56)
    except Exception:
        new_api = True
    dkw = {"dtype": dtype} if new_api else {"torch_dtype": dtype}
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, config=cfg, trust_remote_code=True, **dkw, **kw)
    except Exception as e:      # e.g. a model without SDPA support: retry with its default attention
        if not kw or "out of memory" in str(e).lower():
            raise
        model = AutoModelForCausalLM.from_pretrained(model_dir, config=cfg, trust_remote_code=True, **dkw)
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    return model


def train_classifier(model_dir, texts_tr, y_tr, eval_sets, deadline, log, device=None, max_len=512, depth=0.5, r=16,
                     alpha=32, lr=1e-4, head_lr=1e-4, head_wd=0.01, epochs=2.0, accum=4, tok_budget=8192,
                     lp_files=4000, lp_C=0.05, min_frac=0.3, seed=0, mem_frac=0.9, attn="sdpa"):
    """Fine-tune a LoRA classifier on (texts_tr, y_tr) and score each list of texts in eval_sets.
    Recipe of experiments/finetune.py run A2: head first fitted by logistic regression on frozen features (LP-FT),
    class-balanced loss per micro-batch, `accum` micro-batches per optimizer step, dropout off.
    Training is shortened to fit `deadline` (time.time() seconds); returns None when even `min_frac` of the planned
    steps would not fit, or the GPU has no bf16 support (fp16 training would need loss scaling)."""
    from transformers import AutoTokenizer
    from lmx import _find_blocks, is_oom, fix_sdpa_gqa
    dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        if torch.cuda.get_device_capability(dev)[0] < 8:
            log("fine-tuning skipped: GPU without native bf16"); return None
        # the same attention check as for the feature extraction (this runs in a fresh process): without it, batches
        # without padding get SDPA's slow math kernel on GPUs without flash attention (16% slower steps on ours)
        log(f"fine-tuning: attention {fix_sdpa_gqa(dev)}")
        # the caching allocator gets what is free now, minus a margin for memory outside it (CUDA kernels loaded on
        # first use, cuBLAS/cuDNN): if that runs out, the raw CUDA error cannot always be recovered from
        try:
            free, total = torch.cuda.mem_get_info(dev)
            frac = min(mem_frac, max(0.05, (free - 1.5 * 2 ** 30) / total))
            torch.cuda.set_per_process_memory_fraction(frac, dev)
            log(f"fine-tuning: GPU memory {free / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GB free, "
                f"allocator limit {frac * total / 2 ** 30:.1f} GB")
        except Exception:
            torch.cuda.set_per_process_memory_fraction(mem_frac)
    amp = torch.bfloat16 if dev.type == "cuda" else None
    torch.manual_seed(seed); rng = np.random.RandomState(seed)

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    prefix = [t for t in [tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id] if t is not None]
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    def encode(texts):
        return [prefix + tok(t[: max_len * 24], add_special_tokens=False, truncation=True,
                             max_length=max_len - len(prefix))["input_ids"] for t in texts]

    enc_tr = encode(texts_tr); enc_ev = [encode(t) for t in eval_sets]
    y_np = np.asarray(y_tr).astype(int)
    y_t = torch.tensor(y_np, dtype=torch.float32)

    kw = {"attn_implementation": attn} if attn else {}
    model = load_without_dropout(model_dir, torch.bfloat16 if amp else torch.float32, **kw).to(dev)
    model.requires_grad_(False)
    blocks = _find_blocks(model)
    n_blocks = len(blocks)
    cut = max(1, int(round(depth * n_blocks)))
    par, attr = _parent_of(model, blocks)
    setattr(par, attr, nn.ModuleList(list(blocks)[:cut]))
    blocks = getattr(par, attr)
    if hasattr(model, "lm_head"):
        model.lm_head = nn.Identity()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    decoder = None
    try:
        decoder = model.get_decoder()
    except Exception:
        pass
    if decoder is None or decoder is model:     # some versions return None for e.g. GPT-BigCode (`transformer`)
        decoder = model.base_model

    def last_hidden(inp, att):
        out = decoder(input_ids=inp, attention_mask=att, use_cache=False)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    with torch.no_grad():       # head width from one forward of the truncated model (fails early if the cut broke it)
        model.eval()
        ids = torch.tensor([max(enc_tr[:50], key=len)[:16]], device=dev)
        with (torch.autocast(dev.type, dtype=amp) if amp else torch.autocast(dev.type, enabled=False)):
            d = int(last_hidden(ids, torch.ones_like(ids)).shape[-1])
        model.train()
    head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)).to(dev)
    nn.init.zeros_(head[1].weight); nn.init.zeros_(head[1].bias)
    n_lora = add_lora(blocks, r, alpha)
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except Exception as e:          # without checkpointing the activations of all kept blocks stay in memory
        log(f"gradient checkpointing unavailable ({e!r}) -> smaller batches"); tok_budget = max(1024, tok_budget // 4)
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    log(f"fine-tuning: blocks kept {cut}/{n_blocks}, LoRA layers {n_lora}, "
        f"{sum(p.numel() for p in params) / 1e6:.1f}M trainable, {len(enc_tr)} training files")

    def collate(enc, idx):
        T = max(len(enc[i]) for i in idx)
        inp = torch.full((len(idx), T), pad, dtype=torch.long); att = torch.zeros((len(idx), T), dtype=torch.long)
        for k, i in enumerate(idx):
            inp[k, :len(enc[i])] = torch.tensor(enc[i]); att[k, :len(enc[i])] = 1
        return inp.to(dev), att.to(dev)

    def pooled(inp, att):
        h = last_hidden(inp, att).float()
        m = att.clone()
        if prefix:
            m[:, 0] = 0
        m = m.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp(min=1)

    def logits(inp, att):
        return head(pooled(inp, att)).squeeze(-1)

    def autocast():
        return torch.autocast(dev.type, dtype=amp) if amp else torch.autocast(dev.type, enabled=False)

    @torch.no_grad()
    def predict(enc, fn=logits, width=1):
        model.eval()
        out = np.zeros((len(enc), width), np.float32)

        def run(idx):       # one scoring batch; on out-of-memory it is retried in two halves
            try:
                inp, att = collate(enc, idx)
                with autocast():
                    return fn(inp, att).float().reshape(len(idx), width).cpu().numpy()
            except RuntimeError as e:
                if not is_oom(e) or len(idx) == 1:
                    raise
            inp = att = None            # outside the except block, so the failed batch's tensors can be freed
            torch.cuda.empty_cache()
            return np.concatenate([run(idx[:len(idx) // 2]), run(idx[len(idx) // 2:])])

        for idx in _batches([len(e) for e in enc], tok_budget * 2):
            out[idx] = run(idx)
        model.train()
        return out[:, 0] if width == 1 else out

    t_start = time.time()
    if lp_files > 0:
        # LP-FT: start from a logistic-regression head on frozen features (a zero head plus head lr high enough to move
        # it quickly made run A diverge; with it, training starts near the linear-probe solution)
        from sklearn.linear_model import LogisticRegression
        sub = rng.choice(len(enc_tr), min(lp_files, len(enc_tr)), replace=False)
        if len(set(y_np[sub])) == 2:
            X = predict([enc_tr[i] for i in sub], lambda inp, att: head[0](pooled(inp, att)), d)
            fit = LogisticRegression(C=lp_C, max_iter=2000).fit(X, y_np[sub])
            with torch.no_grad():
                head[1].weight.copy_(torch.tensor(fit.coef_, dtype=head[1].weight.dtype))
                head[1].bias.copy_(torch.tensor(fit.intercept_, dtype=head[1].bias.dtype))
            log(f"fine-tuning: head fitted by logistic regression on {len(sub)} frozen files ({time.time() - t_start:.0f} s)")

    opt = torch.optim.AdamW([{"params": params, "lr": lr, "weight_decay": 0.0},
                             {"params": list(head.parameters()), "lr": head_lr, "weight_decay": head_wd}])
    lengths = [len(e) for e in enc_tr]
    bt = _batches(lengths, tok_budget, rng)
    plan = {"total": max(1, int(len(bt) * epochs) // accum)}          # optimizer steps of `accum` micro-batches
    warm = max(1, int(0.05 * plan["total"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / plan["total"])))))
    n_eval_tok = sum(len(e) for enc in enc_ev for e in enc)
    tok_per_micro = sum(lengths) / max(1, len(bt))
    all_params = params + list(head.parameters())
    step, micro, n_oom, losses, checked, t0 = 0, 0, 0, [], False, time.time()
    model.train()
    opt.zero_grad(set_to_none=True)
    while step < plan["total"]:
        for idx in bt:
            if step >= plan["total"]:
                break
            inp, att = collate(enc_tr, idx)
            try:
                with autocast():
                    yb = y_t[idx].to(dev); lg = logits(inp, att).float(); npos = float(yb.sum())
                    if 0 < npos < len(idx):
                        # class-balanced micro-batch: length-sorted batches are label-skewed (short files are more often
                        # members), so a plain mean would push the bias back and forth between batches
                        wb = torch.where(yb > 0.5, 0.5 / npos, 0.5 / (len(idx) - npos))
                        loss = (F.binary_cross_entropy_with_logits(lg, yb, reduction="none") * wb).sum()
                    else:
                        loss = F.binary_cross_entropy_with_logits(lg, yb)
                (loss / accum).backward()
            except RuntimeError as e:
                if not is_oom(e):
                    raise
                loss = lg = yb = None
                opt.zero_grad(set_to_none=True); micro = 0; torch.cuda.empty_cache(); n_oom += 1
                log(f"fine-tuning: out of memory on {len(idx)} x {inp.shape[1]} tokens ({n_oom}) -> step skipped")
                if n_oom >= 3 and tok_budget > 1024:      # repeated: halve the batch budget for the rest of the run
                    tok_budget //= 2; n_oom = 0; log(f"fine-tuning: token budget per micro-batch -> {tok_budget}")
                    done = step / max(1, plan["total"])
                    bt = _batches(lengths, tok_budget, rng); tok_per_micro = sum(lengths) / max(1, len(bt))
                    plan["total"] = step + max(1, int(len(bt) * epochs * (1 - done)) // accum)
                    break
                continue
            losses.append(loss.item()); micro += 1
            if micro < accum:
                continue
            micro = 0
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step == 10 and not checked:
                # time check: training steps left + scoring (about a third of a training token each) must fit
                checked = True
                per_step = (time.time() - t0) / step
                eval_s = n_eval_tok / (accum * tok_per_micro) * per_step / 3
                need = lambda n: n * per_step + eval_s + 120
                left = deadline - time.time()
                if need(plan["total"] - step) > left:
                    fit = int((left - eval_s - 120) / per_step)
                    if step + fit < min_frac * plan["total"]:
                        log(f"fine-tuning stopped: {per_step:.1f} s/step, {left / 60:.0f} min left is too little"); return None
                    log(f"fine-tuning shortened to {step + fit}/{plan['total']} steps to fit the time budget")
                    plan["total"] = step + fit
                else:
                    log(f"fine-tuning: {per_step:.1f} s/step, {plan['total']} steps (~{need(plan['total'] - step) / 60:.0f} min left)")
            if step % 50 == 0:
                log(f"fine-tuning step {step}/{plan['total']}: loss {np.mean(losses[-50 * accum:]):.4f}")
        else:
            bt = _batches(lengths, tok_budget, rng)
            continue
    out = [predict(enc) for enc in enc_ev]
    log(f"fine-tuning done in {(time.time() - t_start) / 60:.1f} min ({step} steps, final loss "
        f"{np.mean(losses[-50 * accum:]) if losses else float('nan'):.4f})")
    del model, opt, sched, head, params, all_params, decoder, blocks, par
    gc.collect()        # the model sits in reference cycles (nested functions, LoRA wrappers): free it before the next load
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_fold_job(job_path):
    """Child-process entry of pipeline._ft_fold: one cross-fitting fold of train_classifier. The job file names the
    texts file, the fold's training and held-out rows, the deadline and the log; scores go to job['out'] (.npz:
    held-out scores, test scores). No output file means no classifier (the reason is in the log)."""
    import faulthandler, pickle
    faulthandler.enable()       # a hard crash prints the Python stack, which the parent keeps in its log
    with open(job_path, "rb") as f:
        job = pickle.load(f)
    with open(job["data"], "rb") as f:
        data = pickle.load(f)
    t0, log_path = job["t0"], job.get("log_path")

    def log(m):
        line = f"[{(time.time() - t0) / 60:7.1f} min] {m}"
        print(line, flush=True)
        if log_path:
            try:
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:
                pass

    texts, y = data["texts"], np.asarray(data["y"])
    res = train_classifier(job["model_dir"], [texts[i] for i in job["train"]], y[job["train"]],
                           [[texts[i] for i in job["holdout"]], data["test"]], job["deadline"], log,
                           device=job["device"], mem_frac=job["mem_frac"])
    if res is not None:
        np.savez(job["out"], *res)
