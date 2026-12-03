# ===== Run (uses the configuration cell at the top) =====
import glob
import os
import sys

ON_KAGGLE = os.path.isdir("/kaggle/input")


def _model_dirs(root):
    """Directories under root holding a transformers checkpoint (config.json + weights)."""
    out = []
    for cfg in sorted(glob.glob(os.path.join(root, "**", "config.json"), recursive=True)):
        d = os.path.dirname(cfg)
        if glob.glob(os.path.join(d, "*.safetensors")) or glob.glob(os.path.join(d, "*.bin")):
            out.append(d)
    return out


def _first(paths):
    return next((p for p in paths if p and os.path.exists(p)), "")


roots = ["/kaggle/input"] if ON_KAGGLE else []
comp = [os.path.dirname(p) for r in roots for p in sorted(glob.glob(os.path.join(r, "**", "train.csv"), recursive=True))
        if os.path.exists(os.path.join(os.path.dirname(p), "validation.csv"))]
bundled = _first([os.path.join("data", "stage1_labeled.parquet")]
                 + [p for r in roots for p in sorted(glob.glob(os.path.join(r, "**", "stage1_labeled.parquet"), recursive=True))])

def _set(name, explicit, *fallbacks):
    """Precedence: the variable above > an existing environment variable > auto-detected fallbacks."""
    if explicit:
        os.environ[name] = explicit
    elif not os.environ.get(name):
        val = next((f for f in fallbacks if f), "")
        if val:
            os.environ[name] = val


kaggle_models = _model_dirs("/kaggle/input") if ON_KAGGLE and not (TARGET_MODEL_DIR or os.environ.get("PC_MODEL_DIR")
                                                                     or os.environ.get("MIA_MODEL_ID")) else []
if ON_KAGGLE:
    print("checkpoints found under /kaggle/input:", kaggle_models)
_set("PC_MODEL_DIR", TARGET_MODEL_DIR, os.environ.get("MIA_MODEL_ID", ""), kaggle_models[0] if kaggle_models else "")
_set("PC_TEST", EVAL_DATA, "" if os.environ.get("MIA_DATASET_ID") else (comp[0] if comp else ""))  # Stage 1 Kaggle: validation.csv
_set("PC_REF", LABELED_DATA, bundled, comp[0] if comp else "")
_set("PC_OUT_DIR", OUTPUT_DIR, os.environ.get("MIA_OUTPUT_DIR", ""), "/kaggle/working" if ON_KAGGLE else "")
if os.path.isdir(os.environ.get("PC_MODEL_DIR", "")):   # local checkpoint: never touch the network
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
_set("PC_BUDGET_H", str(BUDGET_H) if BUDGET_H else "", "11" if ON_KAGGLE else "20")   # Kaggle sessions end at 12 h
_set("PC_FT", {True: "1", False: "0"}.get(FINE_TUNE, ""), "1")   # fine-tuning stage on unless FINE_TUNE = False
os.environ["PC_KNN"] = "0"     # kNN is not part of the submission (module not shipped)
print({k: v for k, v in sorted(os.environ.items()) if k.startswith(("PC_", "MIA_", "HF_HUB_OFFLINE"))})

sys.path.insert(0, PC_CODE)  # noqa: F821  (defined in the cell after the configuration)
import pipeline  # noqa: E402

pipeline.main()
