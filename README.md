# Poisoned Chalice ICSE 2027: Stage 2 replication package

Authors: Bo-Qing Wu (Chung Yuan Christian University) and Min-Quan Wang (National Yang Ming Chiao Tung University) · Contact: Bo-Qing Wu, g11594015@cycu.edu.tw

File-level membership inference against a code LLM. Every membership signal comes from the target model: its
hidden states and token statistics feed probes that are trained at run time on the labeled Stage 1 files, then a
stacker combines them. The target model is also fine-tuned (LoRA) as a membership classifier on the same labeled
files, cross-fitted in four folds, and its scores join the stacker. The method is described in our paper.

## Contents

| Path | What it is |
|---|---|
| `poisoned_chalice_mia.ipynb` | Self-contained notebook. It writes the modules in `src/` to a temporary directory and runs them. This is the artifact to execute |
| `src/` | The same code as plain files: `pipeline.py` (main flow), `lmx.py` (target-model feature extraction), `probes.py` (probes and stacker), `ftstage.py` (fine-tuning the target model as a classifier), `config_cell.py` and `run_cell.py` (the notebook's first and last code cells) |
| `data/stage1_labeled.parquet` | 51,540 labeled reference files: Stage 1 `train.csv` plus the 2,500 labeled rows of `validation.csv` (columns `sample_id, content, lang, y`, y = 1 for member). Labels describe Stage 1 membership, as provided by the organizers |
| `requirements.txt` | Packages used. All are preinstalled in the official container |
| `LICENSE` | License of our code |

## How to run

1. Open the notebook and edit the **configuration cell** (the first code cell):
   - `TARGET_MODEL_DIR`: local directory of the target model (a `transformers` checkpoint).
   - `EVAL_DATA`: the files to score, as a CSV or parquet file in the `validation.csv` format (`sample_id, content`;
     a `membership` column is ignored), or a directory. In a directory the notebook looks for `validation.csv` (or
     `<Lang>/validation-*.parquet`), then `test.csv`, then a manifest table (CSV, TSV, parquet, JSON or JSONL; a file
     named `*manifest*` first) whose rows hold `sample_id` and either `content` or a file path relative to the
     manifest, and finally the source files themselves (`.go .java .py .rb .rs`, id = file name). Files are read
     byte for byte (UTF-8, line endings kept).
   - `LABELED_DATA`: leave empty to use the bundled `data/stage1_labeled.parquet`.
   - `OUTPUT_DIR`: where the results are written.
   - `FINE_TUNE`: leave `True` (fine-tuning stage on); `False` runs the probes and stacker only.
2. Run all cells. No internet access is needed. With the official container, for example:

   ```
   docker run --rm --gpus all --network none \
     -v /path/to/this/package:/work -v /path/to/model:/model:ro -v /path/to/eval:/eval:ro -v /path/to/out:/output \
     -e MIA_NOTEBOOK_PATH=/work/poisoned_chalice_mia.ipynb -e MIA_MODEL_ID=/model -e PC_TEST=/eval/test.csv \
     ghcr.io/poisoned-chalice/poisoned-chalice-starter:icse-2027
   ```

   Empty configuration variables fall back to environment variables: `MIA_MODEL_ID` or `PC_MODEL_DIR` (model),
   `PC_TEST` or `MIA_DATASET_ID` (files to score: a local file or directory as above, or a Hugging Face dataset id
   with `MIA_LANGUAGE` / `MIA_SPLIT` as in the official starter notebook), `PC_REF` (labeled files), `MIA_OUTPUT_DIR`
   or `PC_OUT_DIR` (output).

## Output

`OUTPUT_DIR/submission.csv` with columns `sample_id, membership_score`: one row per input row, higher means more
likely a member. `predictions.csv` holds the same scores as `sample_id, score` (the official container's format).
The files are written early and overwritten as the run progresses (placeholder, then an unsupervised fallback, then
the probe/stacker scores, then the scores with the fine-tuned classifier if they are better on the labeled files'
out-of-fold predictions), so a valid file exists even if a later stage fails.

## Resources and run time

- Packages: those of the official container (Python 3.12, torch 2.13, transformers 5.15.1, pandas 3.0.5,
  numpy 2.5.2, scikit-learn 1.9.0). Also tested with transformers 4.57. `accelerate` and `lightgbm` are not needed.
- One GPU. Each file is read once, up to 2,048 tokens, in batches of at most 16,384 tokens. The fine-tuning stage
  needs bf16 (Ampere or newer, e.g. A100); on older GPUs it is skipped.
- Measured on an RTX 5060 Ti 16 GB with StarCoder2-3B: about 2.5 h of feature extraction and probe training for
  54,040 files, plus about 12.5 h of fine-tuning (four fold models of about 3.1 h each, 6.5 GB GPU memory), 15 h in
  all; peak RAM below 16 GB. An A100 is several times faster, so a model of the same scale needs well under the 24 h
  limit. `PC_FT_FOLDS=2` halves the fine-tuning time (two fold models on half of the files each, about 0.01 AUC less).
- Safeguards: a 20 h time budget (`PC_BUDGET_H`), of which 30% is kept for fine-tuning; fine-tuning is shortened to fit
  the budget, or skipped if less than 30% of it would fit; each fine-tuning fold runs in its own child process, so even
  a hard crash there leaves the stacker scores in place, and the notebook returns its GPU memory to the driver before
  the fine-tuning starts (the log reports how much is free); if the budget is tight the context is shortened before any
  file is dropped; the number of reference files is capped to the available RAM; fp16 overflow, out-of-memory and
  attention kernel failures are handled by fallbacks.

## Reproducing the Stage 1 submission

Set `TARGET_MODEL_DIR` to StarCoder2-3B, `EVAL_DATA` to the Stage 1 `validation.csv`, and `LABELED_DATA` to the
directory holding `train.csv` and `validation.csv`. Labeled validation rows that are also being scored are removed
from the reference set automatically. On Kaggle, attaching the competition data and the model is enough: the notebook
finds both.

## Optional settings (environment variables)

`PC_BUDGET_H` (hours, default 20), `PC_MAX_LEN` (tokens per file, default 2048), `PC_DTYPE` (`auto`, `fp16`, `bf16`,
`fp32`), `PC_RAM_GB` (RAM to assume instead of measuring it), `PC_MEM_FRAC` (GPU memory fraction, default 0.9),
`PC_K_MIN` (minimum number of labeled files for the supervised stage, default 2000), `PC_FT` (`1` fine-tuning stage on,
`0` off; used when `FINE_TUNE = None`), `PC_FT_FOLDS` (cross-fitting folds of the fine-tuned classifier, default 4).

## Stand-in models (paper, Table II)

These models were used only for the analysis in Table II of the paper; the submission itself uses no model other
than the target. Each stand-in ran the same pipeline with the fine-tuning stage off (`PC_FT=0`) and 20,000 labeled
files. All checkpoints are public on Hugging Face.

| Table II row | Hugging Face checkpoint |
|---|---|
| StarCoder2-3B (also the random-init and no-header controls) | `bigcode/starcoder2-3b` |
| StarCoder2-7B | `bigcode/starcoder2-7b` |
| Qwen2.5-Coder-0.5B / 1.5B / 3B | `Qwen/Qwen2.5-Coder-0.5B`, `Qwen/Qwen2.5-Coder-1.5B`, `Qwen/Qwen2.5-Coder-3B` |
| Granite-3B-Code | `ibm-granite/granite-3b-code-base-2k` |
| Mellum-4B | `JetBrains/Mellum-4b-base` |
| Stable Code 3B | `stabilityai/stable-code-3b` |
| DeepSeek-Coder-1.3B | `deepseek-ai/deepseek-coder-1.3b-base` |
| Yi-Coder-1.5B | `01-ai/Yi-Coder-1.5B` |
| SmolLM2-135M / 1.7B | `HuggingFaceTB/SmolLM2-135M`, `HuggingFaceTB/SmolLM2-1.7B` |
| SmolLM3-3B | `HuggingFaceTB/SmolLM3-3B` |
| GPT-2 XL | `openai-community/gpt2-xl` |
