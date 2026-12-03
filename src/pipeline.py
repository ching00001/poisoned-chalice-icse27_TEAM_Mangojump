"""Poisoned Chalice ICSE27: membership-inference pipeline (Stage 1 and Stage 2 use this same code).

Rule 2.5.d compliance: every membership signal is derived from the TARGET model. The target model reads each file
once; we keep token statistics (loss, Min-K%, Min-K%++, entropy, zlib-calibrated loss, ...) and mean-pooled hidden
states at four relative depths. A supervised attack is trained at run time on the provided labeled files, whose
features also come from the target model:
    linear probes (one per depth) + MLP probe (concatenated depths) [+ optional kNN in the target's representation
    space, PC_KNN=1] -> HistGradientBoosting stacker over [token statistics, probe scores].
No text features, metadata, external corpora or auxiliary models are used for the score.

Order of work (deadline aware):
  1. target features for all test files -> an unsupervised fallback score is written immediately
  2. target features for labeled reference files (stratified order) until the time budget is used up
  3. probes + stacker on the reference files -> supervised scores (fallback kept if too few reference files)
  4. PC_FT=1: the target model fine-tuned as a membership classifier (four folds, cross-fitted); its out-of-fold scores
     join the stacker, and the refit stacker's scores replace step 3's only if they score higher out of fold

Inputs (environment variables; MIA_* follow the official container's notebook):
  model      PC_MODEL_DIR | MIA_MODEL_ID
  test files PC_TEST (parquet/csv/jsonl or a directory with validation.csv)
             | MIA_DATASET_ID [+ MIA_LANGUAGE, MIA_SPLIT=validation, MIA_SAMPLE_LIMIT]
  reference  PC_REF (parquet with sample_id,content[,lang],y | directory with train.csv/validation.csv
             | directory with <Lang>/<split>-*.parquet) | default: Hugging Face Poisoned-Chalice/ICSE-2027-public
  output     PC_OUT_DIR | MIA_OUTPUT_DIR | ./artifacts
             -> predictions.csv (sample_id,score) and submission.csv (sample_id,membership_score)
  options    PC_BUDGET_H (8), PC_MAX_LEN (2048), PC_DTYPE (auto|fp16|bf16|fp32), PC_DEVICE | MIA_DEVICE (cpu forces CPU),
             PC_KNN (0), PC_K_MIN (2000), PC_RAM_GB (RAM to assume; default: measured available RAM),
             PC_CACHE (feature cache directory, optional), PC_MEM_FRAC (0.9),
             PC_FT_FOLDS (4, cross-fitting folds of the fine-tuned classifier),
             PC_FT (0; 1 = cross-fitted fine-tuned classifier as one more stacker feature, see finetune_crossfit:
                    the submission notebook sets 1; mix = one fine-tuned classifier rank-averaged with the stacker,
                    see finetune_stage, not used)
"""
import glob, hashlib, json, os, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

# transformers 5.x reads checkpoint tensors with 4 threads; loading a model a second time in the same process crashed
# there (access violation in core_model_loading, Windows, transformers 5.15.1), and the fine-tuning stage loads the
# target once per fold -> sequential loading (no effect on transformers 4.x)
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

T0 = time.time()
BUDGET_S = float(os.environ.get("PC_BUDGET_H", "8")) * 3600
LANGS = ["go", "java", "python", "ruby", "rust"]
DEPTHS = (0.3, 0.5, 0.7, 0.9)
POOLS = tuple(os.environ.get("PC_POOLS", "mean,max,std,first64").split(","))   # development: other windows via PC_POOLS
TRANS = os.environ.get("PC_TRANS", "0") == "1"   # layer-transition features (under evaluation)
FT = os.environ.get("PC_FT", "0").strip().lower()  # fine-tuned classifier (ftstage.py; the notebook sets PC_FT=1):
FT = FT if FT in ("1", "mix") else ""           # 1 = cross-fitted stacker feature, mix = rank average after the stacker
PUBLIC_DATASET = "Poisoned-Chalice/ICSE-2027-public"


def log(m):
    line = f"[{(time.time() - T0) / 60:7.1f} min] {m}"
    print(line, flush=True)
    if os.environ.get("PC_LOG"):        # optional copy of the log (nbconvert shows cell output only at the end)
        try:
            with open(os.environ["PC_LOG"], "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def remaining():
    return BUDGET_S - (time.time() - T0)


def env(*names, default=None):
    for n in names:
        v = os.environ.get(n, "").strip()
        if v:
            return v
    return default


# ----------------------------------------------------------------------------------------------- data loading
ID_COLS = ["sample_id", "id", "file_id", "sample", "uid", "key", "name"]
TEXT_COLS = ["content", "code", "text", "source", "body", "contents", "file_content"]
PATH_COLS = ["path", "file", "filepath", "file_path", "filename", "file_name", "relative_path", "rel_path"]
CODE_EXT = {".go": "go", ".java": "java", ".py": "python", ".rb": "ruby", ".rs": "rust"}


def _col(df, names):
    """First column of df named like one of names (exact match first, then case-insensitive)."""
    for n in names:
        if n in df.columns:
            return n
    low = {str(c).lower(): c for c in df.columns}
    return next((low[n] for n in names if n in low), None)


def _read_text(path):
    with open(path, encoding="utf-8", errors="replace", newline="") as f:     # keep \r\n as stored (no translation)
        return f.read()


def _normalize(df, base=None):
    """sample_id / content / lang columns. A manifest may list file paths instead of contents (read relative to base)."""
    idc, txc = _col(df, ID_COLS), _col(df, TEXT_COLS)
    if txc is None:
        pc = _col(df, PATH_COLS)
        if pc is None:
            raise KeyError(f"no id/content columns in {list(df.columns)[:10]}")
        paths = df[pc].astype(str)
        full = [p if os.path.isabs(p) else os.path.join(base or ".", p) for p in paths]
        df = df.assign(content=[_read_text(p) if os.path.isfile(p) else "" for p in full])
        if not any(os.path.isfile(p) for p in full):
            raise FileNotFoundError(f"none of the files listed in column {pc!r} exist (base {base})")
        txc = "content"
        if idc is None:
            df = df.assign(sample_id=paths.values)
            idc = "sample_id"
        if "lang" not in df.columns and _col(df, ["language"]) is None:
            df = df.assign(lang=[CODE_EXT.get(os.path.splitext(p)[1].lower(), "") for p in paths])
    if idc is None:
        raise KeyError(f"no id column in {list(df.columns)[:10]}")
    df = df.rename(columns={idc: "sample_id", txc: "content"})
    df["sample_id"] = df["sample_id"].astype(str)
    df["content"] = df["content"].fillna("").astype(str)
    if "lang" not in df.columns and _col(df, ["language"]) is not None:
        df["lang"] = df[_col(df, ["language"])].astype(str).str.lower()
    if "lang" not in df.columns:
        df["lang"] = df["sample_id"].str.split("-").str[0].str.lower()
    else:       # e.g. from file extensions of a manifest's paths: fill the unknown ones from the id prefix
        df["lang"] = df["lang"].fillna("").astype(str)
        df["lang"] = df["lang"].where(df["lang"] != "", df["sample_id"].str.split("-").str[0].str.lower())
    if "y" not in df.columns and "membership" in df.columns:
        lab = {"member": 1, "non-member": 0, "nonmember": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0, "true": 1, "false": 0}
        df["y"] = df["membership"].astype(str).str.strip().str.lower().map(lab)
    return df


def _read_file(path):
    low = path.lower()
    if low.endswith(".parquet"):
        return pd.read_parquet(path)
    if low.endswith(".jsonl"):
        return pd.read_json(path, lines=True)
    if low.endswith(".json"):
        try:
            return pd.read_json(path)
        except ValueError:
            return pd.read_json(path, lines=True)
    if low.endswith(".tsv"):
        return pd.read_csv(path, sep="\t", keep_default_na=False)
    return pd.read_csv(path, keep_default_na=False)


def _read_hf(dataset_id, languages, split):
    from datasets import load_dataset
    parts = []
    for L in languages:
        parts.append(load_dataset(dataset_id, L, split=split).to_pandas())
    return pd.concat(parts, ignore_index=True)


def _read_dir(path, splits):
    """Competition CSVs (train.csv / validation.csv) or the HF layout <Lang>/<split>-*.parquet."""
    parts = []
    for sp in splits:
        p = os.path.join(path, f"{sp}.csv")
        if os.path.exists(p):
            parts.append(pd.read_csv(p, keep_default_na=False))
        for f in sorted(glob.glob(os.path.join(path, "*", f"{sp}-*.parquet"))):
            parts.append(pd.read_parquet(f))
    if not parts:
        raise FileNotFoundError(f"no {splits} files under {path}")
    return pd.concat(parts, ignore_index=True)


TABLE_EXT = (".csv", ".tsv", ".parquet", ".jsonl", ".json")


def _scan_dir(path):
    """Fallback for an input directory without validation.csv (the Stage 2 runner's layout is not documented: 'a fixed
    input directory with a manifest'). Tables (csv/tsv/parquet/json[l]) found up to three levels down: a file named
    *manifest* wins; otherwise the files whose path says test / eval / validation (in that order), else every table
    whose path does not say train. Each table may hold contents or file paths (read relative to the table's folder).
    Without any usable table, the source files themselves (.go/.java/.py/.rb/.rs) are scored, id = path below path."""
    tables = []
    for depth in range(4):
        for f in sorted(glob.glob(os.path.join(path, *(["*"] * depth), "*"))):
            if os.path.isfile(f) and f.lower().endswith(TABLE_EXT) and not os.path.basename(f).startswith("."):
                tables.append(f)
    rel = lambda f: os.path.relpath(f, path).replace("\\", "/").lower()
    groups = [[f for f in tables if "manifest" in os.path.basename(f).lower()]]
    for key in ("test", "eval", "validation", "valid"):
        groups.append([f for f in tables if key in rel(f) and "train" not in rel(f)])
    groups.append([f for f in tables if "train" not in rel(f) and "label" not in rel(f)])
    for group in groups:
        parts = []
        for f in group:
            try:
                parts.append(_normalize(_read_file(f), base=os.path.dirname(f)))
            except Exception as e:
                log(f"input table {f} skipped ({e!r})")
        if parts:
            log(f"test files read from {len(parts)} table(s) under {path}: {[rel(f) for f in group][:5]}")
            return pd.concat(parts, ignore_index=True)
    files = [f for f in sorted(glob.glob(os.path.join(path, "**", "*"), recursive=True))
             if os.path.isfile(f) and os.path.splitext(f)[1].lower() in CODE_EXT]
    if files:
        log(f"no input table under {path}: scoring its {len(files)} source files")
        ids = [os.path.splitext(os.path.basename(f))[0] for f in files]          # file name = id, if unique
        if len(set(ids)) < len(ids):
            ids = [os.path.splitext(os.path.relpath(f, path).replace("\\", "/"))[0] for f in files]
        return pd.DataFrame({"sample_id": ids, "content": [_read_text(f) for f in files],
                             "lang": [CODE_EXT[os.path.splitext(f)[1].lower()] for f in files]})
    raise FileNotFoundError(f"no input table or source files under {path}")


def _read_local_test(p):
    """A file, or a directory: validation.csv / <Lang>/validation-*.parquet as before, then the split named in
    MIA_SPLIT or 'test', then _scan_dir. Returns a normalized frame."""
    if not os.path.isdir(p):
        return _normalize(_read_file(p), base=os.path.dirname(p))
    splits = ["validation"] + [s for s in dict.fromkeys([env("MIA_SPLIT", default="validation"), "test"]) if s != "validation"]
    for sp in splits:
        try:
            return _normalize(_read_dir(p, [sp]), base=p)
        except (FileNotFoundError, KeyError):
            continue
    return _scan_dir(p)


def load_test():
    p = env("PC_TEST")
    ds = env("MIA_DATASET_ID")
    if not p and ds and os.path.exists(ds):      # the official variable pointing at a local file or directory
        p = ds
    if p:
        df = _read_local_test(p)
    else:
        ds = ds or PUBLIC_DATASET
        lang = env("MIA_LANGUAGE")
        df = _read_hf(ds, [lang] if lang else ["Go", "Java", "Python", "Ruby", "Rust"], env("MIA_SPLIT", default="validation"))
        df = _normalize(df)
    lim = env("MIA_SAMPLE_LIMIT", default="").lower()
    if lim not in ("", "none", "all"):
        df = df.iloc[:int(lim)]
    return df[["sample_id", "content", "lang"]].reset_index(drop=True)


def load_ref():
    p = env("PC_REF")
    if p and p.endswith((".parquet", ".csv", ".jsonl")):
        df = _read_file(p)
    elif p:
        df = _read_dir(p, ["train", "validation"])
    else:
        df = pd.concat([_read_hf(PUBLIC_DATASET, ["Go", "Java", "Python", "Ruby", "Rust"], sp) for sp in ["train", "validation"]],
                       ignore_index=True)
    df = _normalize(df)
    df = df[df["y"].isin([0, 1])].copy()
    df["y"] = df["y"].astype(int)
    return df[["sample_id", "content", "lang", "y"]].drop_duplicates("sample_id").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- feature cache
class FeatCache:
    """Optional on-disk cache of target features keyed by sample_id (development / crash recovery).
    A cache directory is only reused for the same model, dtype, max_len and pooled layers."""

    def __init__(self, root, meta):
        self.ok = bool(root)
        self.store = {}
        if not self.ok:
            return
        key = hashlib.sha1(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:12]
        self.dir = os.path.join(root, key)
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(meta, f)
        for fp in sorted(glob.glob(os.path.join(self.dir, "part_*.npz"))):
            z = np.load(fp)
            ids, P = z["ids"], z["pooled"]                  # read each array once (npz re-reads on every access)
            ok = np.isfinite(P.reshape(len(P), -1)).all(1)
            recs = pd.read_parquet(fp.replace(".npz", ".parquet")).to_dict("records")
            for i, sid in enumerate(ids):
                sc = {k: v for k, v in recs[i].items() if v is not None and v == v}
                self.store[str(sid)] = (sc, P[i] if ok[i] else None)
        log(f"feature cache {self.dir}: {len(self.store)} files")

    def get(self, sid):
        return self.store.get(sid)

    def add(self, ids, results):
        good = [(s, r) for s, r in zip(ids, results) if r is not None and r[1] is not None]
        for s, r in zip(ids, results):
            if r is not None:
                self.store[s] = r
        if not self.ok or not good:
            return
        n = len(glob.glob(os.path.join(self.dir, "part_*.npz")))
        fp = os.path.join(self.dir, f"part_{n:04d}.npz")
        np.savez(fp, ids=np.array([s for s, _ in good]).astype(str), pooled=np.stack([r[1] for _, r in good]).astype(np.float16))
        pd.DataFrame([r[0] for _, r in good]).to_parquet(fp.replace(".npz", ".parquet"))


# ------------------------------------------------------------------------------------------- target features
def make_workers(model_dir, max_len, dtype, safe=False):
    import torch
    from lmx import LMX
    n_gpu = torch.cuda.device_count()
    if env("PC_DEVICE", "MIA_DEVICE", default="").lower() == "cpu":     # official container: MIA_DEVICE=cpu
        n_gpu = 0
    mem = float(env("PC_MEM_FRAC", default="0.9"))
    kw = dict(max_len=max_len, dtype=dtype, depths=DEPTHS, tok_budget=16384, safe=safe, pools=POOLS, transitions=TRANS)
    workers = []
    try:
        for g in range(max(1, n_gpu)):
            workers.append(LMX(model_dir, device=f"cuda:{g}" if n_gpu else "cpu", mem_frac=mem if n_gpu else None, **kw))
    except Exception as e:
        log(f"per-device load failed ({e!r})")
        for w in workers:
            del w.model
        workers = []
        torch.cuda.empty_cache()
        if n_gpu > 1:   # model too large for one GPU: shard it over all GPUs
            workers = [LMX(model_dir, device="cuda:0", shard=True, **kw)]
        else:
            raise
    w = workers[0]
    log(f"target model: {len(workers)} worker(s), dtype {w.dtype}, layers {w.keep}/{w.n_layers}, max_len {w.max_len}, "
        f"vocab {w.vocab}, sdpa {w.sdpa_mode}")
    return workers


def release_gpu(note=None):
    """Return this process's cached GPU memory to the driver: the fine-tuning stage runs in child processes, which
    cannot use it otherwise. With `note`, log how much GPU memory is free afterwards."""
    import gc
    import torch
    gc.collect()
    if not torch.cuda.is_available():
        return
    try:
        torch._C._cuda_clearCublasWorkspaces()      # kept for the life of the process otherwise
    except Exception:
        pass
    torch.cuda.empty_cache()
    if note:
        try:
            free, total = torch.cuda.mem_get_info()
            log(f"GPU memory {note}: {free / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GB free; this process holds "
                f"{torch.cuda.memory_reserved() / 2 ** 30:.2f} GB ({torch.cuda.memory_allocated() / 2 ** 30:.2f} GB in use)")
        except Exception:
            pass


def available_ram():
    """Bytes of RAM still available (PC_RAM_GB overrides, e.g. on a desktop whose idle apps can be paged out)."""
    if env("PC_RAM_GB"):
        return float(env("PC_RAM_GB")) * 2 ** 30
    try:
        import psutil
        return float(psutil.virtual_memory().available)
    except Exception:
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return float(line.split()[1]) * 1024
        except Exception:
            pass
    return None


def cap_ref_by_ram(ref, feats_test):
    """Keep the reference set small enough for RAM: its pooled features plus the largest probe matrix (half as large
    again) must fit in 85% of the RAM available after the model is loaded and the test files are extracted.
    A 32B model (d=5120) needs ~165 KB per file, i.e. ~13 GB for 50K reference files. ref is already in stratified
    priority order, so the cap keeps languages and classes balanced."""
    sizes = [f[1].nbytes for f in feats_test if f is not None and f[1] is not None]
    avail = available_ram()
    if not sizes or avail is None:
        return ref
    per = float(np.median(sizes)) + 3000          # + scalar dict and list overhead
    n_max = int(0.85 * avail / (1.5 * per))
    if n_max < len(ref):
        log(f"RAM: {avail / 2 ** 30:.1f} GB available, {per / 1024:.0f} KB per file -> reference capped at {n_max} of "
            f"{len(ref)} files")
        return ref.iloc[:max(n_max, 0)].reset_index(drop=True)
    return ref


def run_parallel(workers, texts, deadline):
    res = [None] * len(texts)
    parts = np.array_split(np.random.RandomState(1).permutation(len(texts)), len(workers))

    def run(w, idx):
        try:
            out = w.extract([texts[i] for i in idx], deadline=deadline, progress_every=0)
            for i, o in zip(idx, out):
                res[i] = o
        except Exception as e:
            log(f"worker failed: {e!r}")
    th = [threading.Thread(target=run, args=(w, p)) for w, p in zip(workers, parts)]
    [t.start() for t in th]
    [t.join() for t in th]
    return res


def extract(workers, cache, df, deadline, chunk=4000, label=""):
    """Features for df rows in order (cached rows reused); stops at the deadline. Returns list aligned with df."""
    ids = df["sample_id"].tolist(); texts = df["content"].tolist()
    out = [cache.get(s) for s in ids]
    todo = [i for i, o in enumerate(out) if o is None]
    log(f"{label}: {len(ids) - len(todo)} cached, {len(todo)} to extract")
    t = time.time(); done = 0
    for s in range(0, len(todo), chunk):
        if time.time() > deadline:
            break
        idx = todo[s:s + chunk]
        res = run_parallel(workers, [texts[i] for i in idx], deadline)
        cache.add([ids[i] for i in idx], res)
        for i, r in zip(idx, res):
            out[i] = r
        done += sum(r is not None for r in res)
        log(f"{label}: {done}/{len(todo)} extracted ({done / max(1e-9, time.time() - t):.1f} files/s)")
    return out


def fit_max_len(workers, df, n_total, reserve_s):
    """Shrink max_len if test + reference files cannot all be processed within the budget.
    Time is taken to scale with the tokens actually processed (files shorter than the cap cost the same), measured on
    a sample of test files. Measured with StarCoder2-3B (MLP probe, val AUC): at a fixed number of reference files a
    shorter context costs little (49K files: 0.844 at 256 tokens, 0.848 at 512, 0.853 at 2048; 256 is 4x faster than 2048), while fewer reference files cost a
    lot (20K files at 2048: 0.816), so the largest max_len that still lets every file be processed is chosen."""
    rng = np.random.RandomState(2)
    sample = df["content"].iloc[rng.choice(len(df), min(64, len(df)), replace=False)].tolist()
    t = time.time(); run_parallel(workers, sample, None); dt = (time.time() - t) / max(1, len(sample))
    avail = remaining() - reserve_s
    cur = workers[0].max_len
    lens = np.array([len(workers[0].encode(s)) for s in sample])
    for ml in [cur, 1536, 1024, 768, 512, 384, 256]:
        if ml > cur:
            continue
        share = np.minimum(lens, ml).sum() / max(1, np.minimum(lens, cur).sum())
        est = dt * n_total * share
        if est < 0.9 * avail or ml == 256:
            for w in workers:
                w.max_len = ml
            log(f"throughput {dt * 1000:.0f} ms/file at max_len {cur}; using max_len {ml} (est. {est / 60:.0f} min for {n_total} files)")
            return ml


# ----------------------------------------------------------------------------------------------- scoring
def unsupervised_score(S):
    """Fallback without labels: zlib-calibrated loss (lower = member), plain loss if missing."""
    z = S["zlib_ratio"] if "zlib_ratio" in S else pd.Series(np.nan, index=S.index)
    l = S["loss"] if "loss" in S else pd.Series(np.nan, index=S.index)
    s = -z.where(z.notna(), l)
    return s.fillna(s.median() if s.notna().any() else 0.0).to_numpy(float)


def supervised_scores(feats_ref, y_ref, lang_ref, feats_test, lang_test, use_knn, ids_ref=None, ids_test=None, dump_dir=None):
    from probes import linear_probe_oof, mlp_probe_oof, fit_stacker, tpr_at_fpr
    from sklearn.metrics import roc_auc_score
    keep_r = [i for i, f in enumerate(feats_ref) if f is not None and f[1] is not None]
    fr = [feats_ref[i] for i in keep_r]; yr = np.asarray(y_ref)[keep_r]; lr = np.asarray(lang_ref)[keep_r]
    strat = pd.Series(lr).astype(str).str.cat(pd.Series(yr).astype(str), sep="_").to_numpy()
    shp = fr[0][1].shape
    n_depth, d = shp[0], shp[-1]
    pools = list(POOLS) if len(shp) == 3 else ["mean"]
    ok_t = np.array([f is not None and f[1] is not None for f in feats_test])
    get = (lambda v, j, p: v[j, p]) if len(shp) == 3 else (lambda v, j, p: v[j])
    def mat(feats, cols):
        """fp16 matrix [n, len(cols) * d] of the (depth, pooling) blocks, filled in place (no stack/hstack copies:
        with 50K files a 2-pooling x 4-depth matrix is 2.4 GB)."""
        X = np.zeros((len(feats), len(cols) * d), np.float16)
        for i, f in enumerate(feats):
            if f is not None and f[1] is not None:
                for c, (j, p) in enumerate(cols):
                    X[i, c * d:(c + 1) * d] = get(f[1], j, p)
        return X

    H = lambda feats, j, p=0: mat(feats, [(j, p)])
    HC = lambda feats, ps: mat(feats, [(j, p) for p in ps for j in range(n_depth)])
    Sr = pd.DataFrame([f[0] for f in fr]); St = pd.DataFrame([f[0] if f is not None else {} for f in feats_test]).reindex(columns=Sr.columns)
    # layer-transition statistics (PC_TRANS=1): raw columns go to an MLP probe, not to the stacker
    tr_cols = [c for c in Sr.columns if len(c) > 5 and c.startswith("tr") and c[2:4].isdigit() and c[4] == "_"]
    raw_tr = (Sr[tr_cols].copy(), St[tr_cols].copy()) if tr_cols else None
    Fr = Sr.drop(columns=tr_cols); Ft = St.drop(columns=tr_cols)
    if raw_tr is not None:
        Xr = raw_tr[0].to_numpy(float); Xt = raw_tr[1].to_numpy(float)
        mu, sd = np.nanmean(Xr, 0), np.nanstd(Xr, 0) + 1e-6
        Xr = np.nan_to_num((Xr - mu) / sd).clip(-20, 20); Xt = np.nan_to_num((Xt - mu) / sd).clip(-20, 20)
        o, t = mlp_probe_oof(Xr.astype(np.float32), yr, Xt.astype(np.float32), strat, hidden=256, log=lambda m: None)
        Fr["MLP_trans"] = o; Ft["MLP_trans"] = np.where(ok_t, t, np.nan)
        log(f"MLP probe (layer transitions, {len(tr_cols)} features): ref-OOF AUC {roc_auc_score(yr, o):.4f} "
            f"TPR@1% {tpr_at_fpr(yr, o):.4f}")
    for j in range(n_depth):
        o, t = linear_probe_oof(H(fr, j), yr, H(feats_test, j), strat)
        Fr[f"LP{j}"] = o; Ft[f"LP{j}"] = np.where(ok_t, t, np.nan)
        log(f"linear probe depth {j}: ref-OOF AUC {roc_auc_score(yr, o):.4f}")
    o, t = mlp_probe_oof(HC(fr, [0]), yr, HC(feats_test, [0]), strat, log=log)
    Fr["MLP"] = o; Ft["MLP"] = np.where(ok_t, t, np.nan)
    log(f"MLP probe: ref-OOF AUC {roc_auc_score(yr, o):.4f} TPR@1% {tpr_at_fpr(yr, o):.4f}")
    # extra MLP probes on other poolings (each view alone, plus mean + first64); measured with StarCoder2-3B on 20K
    # reference files they add about +0.01 stacker ref-OOF AUC
    combos = [[p] for p in pools[1:]] + [["mean", p] for p in pools if p.startswith("first")]
    for c in combos:
        ps = [pools.index(p) for p in c]
        o, t = mlp_probe_oof(HC(fr, ps), yr, HC(feats_test, ps), strat, log=lambda m: None)
        name = "MLP_" + "_".join(c)
        Fr[name] = o; Ft[name] = np.where(ok_t, t, np.nan)
        log(f"MLP probe ({'+'.join(c)}): ref-OOF AUC {roc_auc_score(yr, o):.4f} TPR@1% {tpr_at_fpr(yr, o):.4f}")
    if use_knn:
        try:
            from embknn import emb_knn
        except ImportError:         # the submission notebook does not ship the (disabled) kNN module
            log("embknn module not available -> kNN skipped")
            use_knn = False
    if use_knn:
        j = int(np.argmin([abs(x - 0.5) for x in DEPTHS]))
        er, et = emb_knn(H(fr, j), yr, lr, H(feats_test, j), np.asarray(lang_test), 256, True, pre="EK")
        et.loc[~ok_t, :] = np.nan
        Fr = pd.concat([Fr, er], axis=1); Ft = pd.concat([Ft, et], axis=1)
        log(f"target-representation kNN: ref-LOO AUC {roc_auc_score(yr, er['EK_w20']):.4f}")
    if dump_dir:   # development only (PC_DUMP=1): component scores for analysis
        Fr.assign(sample_id=np.asarray(ids_ref)[keep_r], y=yr, lang=lr).to_parquet(os.path.join(dump_dir, "components_ref.parquet"))
        Ft.assign(sample_id=np.asarray(ids_test), lang=np.asarray(lang_test)).to_parquet(os.path.join(dump_dir, "components_test.parquet"))
        if raw_tr is not None:
            raw_tr[0].assign(sample_id=np.asarray(ids_ref)[keep_r]).to_parquet(os.path.join(dump_dir, "transitions_ref.parquet"))
            raw_tr[1].assign(sample_id=np.asarray(ids_test)).to_parquet(os.path.join(dump_dir, "transitions_test.parquet"))
    oof, pt = fit_stacker(Fr.to_numpy(float), yr, Ft.to_numpy(float), strat, log=log)
    log(f"stacker: ref-OOF AUC {roc_auc_score(yr, oof):.4f} TPR@1% {tpr_at_fpr(yr, oof):.4f} on {len(yr)} reference files "
        f"({Fr.shape[1]} features)")
    return pt, oof, np.asarray(keep_r), (Fr, Ft, yr, strat)


def finetune_crossfit(model_dir, ref, keep_r, test, deadline, n_folds=None):
    """PC_FT=1 (set by the submission notebook): the target fine-tuned as a membership classifier (ftstage.py), cross-fitted so it can
    enter the stacker like the probes. The reference files with features are split into n_folds stratified folds
    (PC_FT_FOLDS, default 4: each classifier trains on 3/4 of the files; with 2 folds, on half of them, it was clearly
    weaker: held-out AUC 0.838 vs 0.857 on the same 12,260 files, StarCoder2-3B); for each fold a classifier is fine-tuned
    on the other folds and scores the held-out fold (out-of-fold column for the stacker) and the test files (averaged
    over the fold models). Each fold gets an equal share of the time left. Each fold runs in its own child process
    (_ft_fold). Returns (oof, test scores), or None if a fold could not be trained."""
    import pickle, shutil, tempfile
    import torch
    from sklearn.model_selection import StratifiedKFold
    cpu = env("PC_DEVICE", "MIA_DEVICE", default="").lower() == "cpu" or torch.cuda.device_count() == 0
    if cpu and env("PC_FT_CPU", default="0") != "1":        # PC_FT_CPU=1: CPU smoke tests only (far too slow otherwise)
        log("fine-tuning skipped: no GPU")
        return None
    y = ref["y"].values[keep_r].astype(int)
    strat = ref["lang"].astype(str).values[keep_r] + "_" + y.astype(str)
    cut = 512 * 24      # ftstage reads at most max_len x 24 characters of a file
    texts = [t[:cut] for t in ref["content"].astype(str).values[keep_r]]
    test_texts = [t[:cut] for t in test["content"].astype(str).tolist()]
    oof = np.full(len(y), np.nan); pt = np.zeros(len(test_texts))
    n_folds = n_folds or int(env("PC_FT_FOLDS", default="4"))
    n_folds = max(2, min(n_folds, int(pd.Series(strat).value_counts().min())))   # every fold needs each language x label
    folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=0).split(np.zeros(len(y)), strat))
    work = tempfile.mkdtemp(prefix="pc_ft_")
    try:
        data = os.path.join(work, "texts.pkl")
        with open(data, "wb") as f:
            pickle.dump({"texts": texts, "y": y, "test": test_texts}, f, protocol=4)
        for i, (tr, ho) in enumerate(folds):
            fold_deadline = time.time() + (deadline - time.time()) / (n_folds - i)
            log(f"fine-tuning fold {i + 1}/{n_folds}: {len(tr)} training files, {len(ho)} held out")
            res = _ft_fold(dict(model_dir=model_dir, data=data, train=tr, holdout=ho, deadline=fold_deadline,
                                device="cpu" if cpu else "cuda:0", mem_frac=float(env("PC_MEM_FRAC", default="0.9")),
                                t0=T0, log_path=env("PC_LOG"), out=os.path.join(work, f"fold{i}.npz")))
            if res is None:
                return None
            oof[ho] = res[0]; pt += res[1] / n_folds
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return oof, pt


def _ft_fold(job):
    """One cross-fitting fold of ftstage.train_classifier in a child process (ftstage.run_fold_job). Every fold then
    loads the model in a fresh process, as in the 49K cross-fitting test, and a hard crash ends only the child, so the
    stacker scores already written stay (on Windows, transformers 5.15.1 crashed with an access violation when it
    loaded the model a second time in one process). Returns [held-out scores, test scores] or None."""
    import pickle, re, subprocess
    code = os.path.dirname(os.path.abspath(__file__))
    jp = job["out"] + ".job.pkl"
    with open(jp, "wb") as f:
        pickle.dump(job, f, protocol=4)
    cmd = [sys.executable, "-c", "import sys; sys.path.insert(0, sys.argv[1]); import ftstage; ftstage.run_fold_job(sys.argv[2])",
           code, jp]
    child_env = dict(os.environ, PYTHONIOENCODING="utf-8", TQDM_DISABLE="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=code, env=child_env,
                             text=True, encoding="utf-8", errors="replace")
    except OSError as e:
        log(f"fine-tuning fold: child process could not start ({e!r})")
        return None
    watchdog = threading.Timer(max(60.0, job["deadline"] - time.time() + 900), p.kill)   # the child keeps its own deadline
    watchdog.daemon = True
    watchdog.start()
    own = re.compile(r"^\[\s*[\d.]+ min\] ")
    for line in p.stdout:       # the child's log lines are already in PC_LOG; keep warnings and errors there too
        line = line.rstrip("\n")
        print(line, flush=True)
        if line.strip() and not own.match(line) and job.get("log_path"):
            try:
                with open(job["log_path"], "a", encoding="utf-8") as f:
                    f.write("    | " + line + "\n")
            except Exception:
                pass
    rc = p.wait()
    watchdog.cancel()
    if rc != 0:
        log(f"fine-tuning fold failed (child process exit code {rc})")
        return None
    if not os.path.exists(job["out"]):      # the child logged why (no bf16, too little time)
        return None
    with np.load(job["out"]) as z:
        return [z["arr_0"], z["arr_1"]]


def finetune_stage(model_dir, ref, keep_r, oof, test, stack_score, deadline):
    """PC_FT=mix (not used): fine-tune the target model as a membership classifier (ftstage.py) on 90% of the
    reference files that have features, score the other 10% and the test files, and rank-average the classifier with
    the stacker. The weight is the one that works best on the 10% holdout, where both scores are out-of-sample (the
    stacker's out-of-fold scores, the classifier never trained on them). Returns None to keep the stacker scores."""
    import torch
    from ftstage import train_classifier, pick_weight
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    cpu = env("PC_DEVICE", "MIA_DEVICE", default="").lower() == "cpu" or torch.cuda.device_count() == 0
    if cpu and env("PC_FT_CPU", default="0") != "1":        # PC_FT_CPU=1: CPU smoke tests only (far too slow otherwise)
        log("fine-tuning skipped: no GPU")
        return None
    y = ref["y"].values[keep_r].astype(int)
    strat = ref["lang"].astype(str).values[keep_r] + "_" + y.astype(str)
    tr, ho = train_test_split(np.arange(len(keep_r)), test_size=0.1, stratify=strat, random_state=0)
    texts = ref["content"].astype(str).values[keep_r]
    res = train_classifier(model_dir, list(texts[tr]), y[tr], [list(texts[ho]), test["content"].astype(str).tolist()],
                           deadline, log, device="cpu" if cpu else "cuda:0",
                           mem_frac=float(env("PC_MEM_FRAC", default="0.9")))
    if res is None:
        return None
    s_ho, s_te = res
    w, objs = pick_weight(oof[ho], s_ho, y[ho])
    log(f"fine-tuned classifier: holdout AUC {roc_auc_score(y[ho], s_ho):.4f} (stacker out-of-fold "
        f"{roc_auc_score(y[ho], oof[ho]):.4f}); rank-average weight {w} (holdout objective {objs[0]:.4f} -> {max(objs):.4f})")
    if w <= 0:
        return None
    n = len(s_te)
    return (1 - w) * rankdata(stack_score) / n + w * rankdata(s_te) / n


def write_outputs(test, score, out_dir, note):
    s = np.asarray(score, float)
    s = np.where(np.isfinite(s), s, np.nanmedian(s[np.isfinite(s)]) if np.isfinite(s).any() else 0.0)
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame({"sample_id": test["sample_id"], "score": s}).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    pd.DataFrame({"sample_id": test["sample_id"], "membership_score": s}).to_csv(os.path.join(out_dir, "submission.csv"), index=False)
    log(f"wrote {len(s)} scores ({note}) to {out_dir}")


# ----------------------------------------------------------------------------------------------------- main
def main():
    import torch
    out_dir = env("PC_OUT_DIR", "MIA_OUTPUT_DIR", default="artifacts")
    model_dir = env("PC_MODEL_DIR", "MIA_MODEL_ID")
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}.get(env("PC_DTYPE", default="auto"))
    k_min = int(env("PC_K_MIN", default="2000"))
    use_knn = env("PC_KNN", default="0") == "1"

    test = load_test()
    try:
        ref = load_ref()
    except Exception as e:      # e.g. offline without a local copy: still score every test file (unsupervised fallback)
        log(f"labeled reference files could not be loaded ({e!r}) -> unsupervised fallback only")
        ref = pd.DataFrame({"sample_id": pd.Series(dtype=str), "content": pd.Series(dtype=str),
                            "lang": pd.Series(dtype=str), "y": pd.Series(dtype=int)})
    n0 = len(ref)
    ref = ref[~ref["sample_id"].isin(set(test["sample_id"]))].reset_index(drop=True)
    log(f"test {len(test)} files {test['lang'].value_counts().to_dict()}; reference {len(ref)} labeled files "
        f"({n0 - len(ref)} test files removed)")
    write_outputs(test, np.zeros(len(test)), out_dir, "placeholder")

    try:
        workers = make_workers(model_dir, int(env("PC_MAX_LEN", default="2048")), dtype)
    except Exception as e:          # never let the notebook fail: the placeholder file is already written
        log(f"target model load failed ({e!r}) -> retrying in safe mode")
        torch.cuda.empty_cache()
        try:
            workers = make_workers(model_dir, int(env("PC_MAX_LEN", default="2048")), dtype, safe=True)
        except Exception as e2:
            log(f"target model could not be loaded ({e2!r}); keeping the placeholder scores")
            return
    reserve = max(20 * 60, 0.05 * BUDGET_S)          # time kept for probes, stacker and writing
    if FT:          # and for fine-tuning (shortened or skipped by ftstage if it does not fit)
        reserve = max(reserve, 0.3 * BUDGET_S)
    test_langs = set(test["lang"])
    rng = np.random.RandomState(0)
    order = np.concatenate([rng.permutation(np.where((ref["lang"] == L) & (ref["y"] == y))[0]) for L in LANGS for y in (0, 1)])
    order = order[np.argsort(rng.rand(len(order)))]
    pri = np.array([0 if ref["lang"].values[i] in test_langs else 1 for i in order])
    ref = ref.iloc[order[np.argsort(pri, kind="stable")]].reset_index(drop=True)

    meta = {"model": str(model_dir), "dtype": str(workers[0].dtype), "max_len": workers[0].max_len, "layers": workers[0].keep,
            "pools": list(POOLS), **({"trans": True} if TRANS else {})}
    cache = FeatCache(env("PC_CACHE"), meta)
    n_uncached = sum(cache.get(s) is None for s in test["sample_id"]) + sum(cache.get(s) is None for s in ref["sample_id"])
    if n_uncached:
        ml = fit_max_len(workers, test, n_uncached, reserve)
        if ml != meta["max_len"]:
            meta["max_len"] = ml
            cache = FeatCache(env("PC_CACHE"), meta)

    feats_test = extract(workers, cache, test, T0 + BUDGET_S - reserve, label="test")
    n_ok = sum(f is not None and f[1] is not None for f in feats_test)
    if n_ok < 0.5 * len(test):
        # the fast path (SDPA + GQA patch) failed for this model: reload in safe mode and retry the failed files
        log(f"only {n_ok}/{len(test)} test files extracted -> reloading the target model in safe mode (eager attention)")
        for w in workers:
            del w.model
        torch.cuda.empty_cache()
        workers = make_workers(model_dir, workers[0].max_len, dtype, safe=True)
        bad = [i for i, f in enumerate(feats_test) if f is None or f[1] is None]
        for s in test["sample_id"].values[bad]:
            cache.store.pop(s, None)
        redo = extract(workers, cache, test.iloc[bad], T0 + BUDGET_S - reserve, label="test (safe mode)")
        for i, r in zip(bad, redo):
            feats_test[i] = r
    St = pd.DataFrame([f[0] if f is not None else {} for f in feats_test])
    fallback = unsupervised_score(St)
    write_outputs(test, fallback, out_dir, "unsupervised fallback")

    ref = cap_ref_by_ram(ref, feats_test)
    feats_ref = extract(workers, cache, ref, T0 + BUDGET_S - reserve, label="reference")
    for w in workers:
        del w.model
        w._ctx = {}             # the last batch's pooled tensors
    workers = w = None
    release_gpu()

    n_ref = sum(f is not None and f[1] is not None for f in feats_ref)
    n_test_ok = sum(f is not None and f[1] is not None for f in feats_test)
    log(f"features: test {n_test_ok}/{len(test)}, reference {n_ref}/{len(ref)}")
    if n_ref < k_min or len(set(ref["y"].values[[i for i, f in enumerate(feats_ref) if f is not None]])) < 2:
        log("too few labeled reference files -> keeping the unsupervised fallback")
        return
    try:
        score, oof, keep_r, stack_in = supervised_scores(feats_ref, ref["y"].values, ref["lang"].values, feats_test,
                                                         test["lang"].values, use_knn, ref["sample_id"].values,
                                                         test["sample_id"].values,
                                                         out_dir if env("PC_DUMP", default="0") == "1" else None)
        score = np.where(np.isfinite(score), score, np.nan)
        miss = ~np.isfinite(score)
        if miss.any():   # files without target features get the median score
            score[miss] = np.nanmedian(score)
        write_outputs(test, score, out_dir, f"supervised attack, knn={'on' if use_knn else 'off'}")
    except Exception as e:
        log(f"supervised attack failed: {e!r} -> keeping the unsupervised fallback")
        return
    if FT:      # the pooled features (several GB, also held by the cache) are no longer needed: free them, and the
        cache = feats_ref = feats_test = None   # probes' cached GPU memory, before the fine-tuning (child processes)
        release_gpu("before fine-tuning")
    if FT == "mix":
        try:
            mixed = finetune_stage(model_dir, ref, keep_r, oof, test, score, T0 + BUDGET_S - 300)
            if mixed is not None:
                write_outputs(test, mixed, out_dir, "supervised attack + fine-tuned classifier")
        except Exception as e:      # the stacker scores are already written
            log(f"fine-tuning stage failed: {e!r} -> keeping the stacker scores")
    elif FT == "1":
        try:
            from probes import fit_stacker
            from ftstage import mix_objective
            from sklearn.metrics import roc_auc_score
            res = finetune_crossfit(model_dir, ref, keep_r, test, T0 + BUDGET_S - 600)
            if res is not None:
                Fr, Ft, yr, strat = stack_in
                Fr = Fr.assign(MLP_ft=res[0]); Ft = Ft.assign(MLP_ft=res[1])
                if env("PC_DUMP", default="0") == "1":      # development only: the dump again with the classifier
                    try:                                    # column, and the stacker-only scores
                        Fr.assign(sample_id=ref["sample_id"].values[keep_r], y=yr, lang=ref["lang"].values[keep_r]
                                  ).to_parquet(os.path.join(out_dir, "components_ref.parquet"))
                        Ft.assign(sample_id=test["sample_id"].values, lang=test["lang"].values
                                  ).to_parquet(os.path.join(out_dir, "components_test.parquet"))
                        pd.DataFrame({"sample_id": test["sample_id"], "membership_score": score}).to_csv(
                            os.path.join(out_dir, "submission_stacker.csv"), index=False)
                    except Exception as e:
                        log(f"development dump failed: {e!r}")
                log(f"fine-tuned classifier (cross-fitted): ref-OOF AUC {roc_auc_score(yr, res[0]):.4f}")
                oof2, pt2 = fit_stacker(Fr.to_numpy(float), yr, Ft.to_numpy(float), strat, log=log)
                o1, o2 = mix_objective(yr, oof), mix_objective(yr, oof2)
                log(f"stacker with the fine-tuned classifier: ref-OOF AUC {roc_auc_score(yr, oof2):.4f} (without "
                    f"{roc_auc_score(yr, oof):.4f}); objective {o2:.4f} vs {o1:.4f}")
                if o2 > o1:     # adopted only if it helps on the reference files' out-of-fold scores
                    pt2 = np.where(np.isfinite(pt2), pt2, np.nan)
                    if (~np.isfinite(pt2)).any():
                        pt2[~np.isfinite(pt2)] = np.nanmedian(pt2)
                    write_outputs(test, pt2, out_dir, "supervised attack with the fine-tuned classifier")
                else:
                    log("fine-tuned classifier not adopted (no out-of-fold gain) -> keeping the stacker scores")
        except Exception as e:      # the stacker scores are already written
            log(f"fine-tuning stage failed: {e!r} -> keeping the stacker scores")


if __name__ == "__main__":
    main()
