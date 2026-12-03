# ===== Configuration: edit these variables =====
# All membership signal is derived from the target model (rule 2.5.d); see the first markdown cell.
TARGET_MODEL_DIR = ""   # target model: local transformers checkpoint directory (config.json + weights)
EVAL_DATA = ""          # files to score: CSV / parquet in the validation.csv format (sample_id, content[, membership]),
                        # or a directory with validation.csv / test.csv, a manifest table (csv/tsv/parquet/json[l]:
                        # sample_id + content or file paths), or just the source files. Every row gets a score.
LABELED_DATA = ""       # labeled reference files used to train the probes at run time: the bundled
                        # data/stage1_labeled.parquet (train.csv + labeled validation rows of Stage 1), or a
                        # directory with train.csv / validation.csv
OUTPUT_DIR = ""         # submission.csv (sample_id, membership_score) and predictions.csv (sample_id, score)
BUDGET_H = None         # wall-clock budget in hours; None -> 11 on Kaggle, 20 elsewhere (DelftBlue limit: 24 h)
FINE_TUNE = True        # also fine-tune the target model as a membership classifier (needs a bf16 GPU; about 2x the
                        # feature-extraction time for a 3B model); False: probes + stacker only;
                        # None: environment variable PC_FT (1 or 0), default on
# Empty values fall back to the official container's MIA_* environment variables, then to auto-detection.
# Runs offline: nothing is downloaded when the model and data are local paths.
