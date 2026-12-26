# MINT-IQA Stage 1 — Clean & Bug-Fixed Reimplementation

This folder is a clean, readable Stage 1 (multi-perspective scoring) reimplementation of [`MINT-IQA`](../MINT-IQA) that leaves the original paper repo untouched for reference.

## What We Fixed vs Original `MINT-IQA`

| # | Original Repo Bug / Limitation | Fix in `stage1_reimpl/` | Where |
|---|---|---|---|
| 1 | Hardcoded `/DATA/DATA3/wjr/...` paths & `cuda:2`/`cuda:1` | Clean CLI flags (`--train_json`, `--img_dir`, `--device auto`) | [`config.py`](config.py) |
| 2 | `moz2` (Authenticity) & `moz3` (Correspondence) commented out | All 3 heads train jointly with **masked L1 loss** | [`train.py`](train.py), [`metrics.py`](metrics.py) |
| 3 | `datasetllm.py` crashes on `LIVE`/`KADID-10k`/`CLIVE` (no `moz2`/`moz3`/`q1`/`a1`) | Unified `parse_records()` with `score_mask` (`[1,1,1]` vs `[1,0,0]`) + auto-deduplication for `AIGIQA2023.json` (4 Q&A rows per image) | [`dataset.py`](dataset.py) |
| 4 | `inference.py` only handles 1 image at a time | `batch_infer.py` handles 1 image, a folder, or a JSON manifest in batches and exports CSV/JSON | [`batch_infer.py`](batch_infer.py) |
| 5 | `quality_regression` stacks 2 `nn.Linear` layers with **no activation** | Added `GELU` + `Dropout` inside `NonlinearRegressionHead` | [`model.py`](model.py) |
| 6 | `MINTIQA.py` uses `tq_ids`/`ti_ids`/`to_ids` without unpacking (`NameError`); `inference.py` caps prompt at 35 tokens | Added `unpack_mint_batch()` helper + raised default `--max_len` to `77` | [`model.py`](model.py), [`config.py`](config.py) |

## End-to-End Tensor Shapes (Quick Reference for Your Meeting)

1. **Image input:** `PIL.Image` → RGB → Resize shorter side `224` (bicubic) → CenterCrop `224×224` → `[0, 1]` → CLIP Normalize → `[B, 3, 224, 224]`
2. **Prompt input:** Tokenizer (pad/truncate to `L=77`) → `input_ids [B, 77]`, `attention_mask [B, 77]`
3. **Targets & mask:** `targets [B, 3]` (`quality`, `authenticity`, `correspondence`), `score_mask [B, 3]` (`[1,1,1]` for `AIGIQA2023+`, `[1,0,0]` for `LIVE`/`KADID-10k`/`CLIVE`)
4. **Model output:** `preds [B, 3]` (scaled `×100` for display in `batch_infer.py`)
5. **Metrics:** `SROCC` (Spearman rank), `PLCC` (Pearson linear), `KROCC` (Kendall rank)

## How to Run

### 1. Verify right now (no GPU / no datasets needed)
```bash
python -m stage1_reimpl.test_smoke
```
This checks all 9 JSON files in `MINT-IQA/`, preprocessing on `MINT-IQA/0.png`, and correlation metrics. If PyTorch is installed, it also runs a full `train.py` + `batch_infer.py` smoke test with `--backbone dummy`.

### 2. Install Dependencies (Laptop CPU, Colab, or Kaggle)
```bash
pip install -r stage1_reimpl/requirements.txt
```
> On Kaggle / Google Colab, `torch`, `numpy`, `scipy`, and `Pillow` are already preinstalled.

### 3. Run in Kaggle (Recommended for Free GPU)
1. **Import the notebook:** In Kaggle, go to **Create → New Notebook → File → Import Notebook → GitHub**, paste this repository URL, and select `kaggle_stage1.ipynb`.
2. **Enable GPU & Internet:** In the Kaggle notebook sidebar, set **Accelerator** to **GPU T4 x2** (or **GPU P100**) and turn **Internet** **On** (required to clone GitHub repos and download `openai/clip-vit-base-patch32`).
3. **Clone into `stage1_reimpl/`:** Because `stage1_reimpl` uses package-relative imports, clone this repository into a folder named `stage1_reimpl` (the first cell of `kaggle_stage1.ipynb` handles this automatically):
```bash
git clone https://github.com/the-misfittoy/mint-iqa-stage1.git stage1_reimpl
git clone https://github.com/IntMeGroup/MINT-IQA.git
python -m stage1_reimpl.test_smoke
```
4. **Attach your image dataset** via **+ Add Input** on Kaggle (it will appear under `/kaggle/input/<dataset-name>/`) and update `IMG_DIR` in the notebook.

### 4. Train on `AIGIQA2023+` (3 scores)
```bash
python -m stage1_reimpl.train \
  --train_json MINT-IQA/mytraindict_llm.json \
  --val_json MINT-IQA/mytestdict_llm.json \
  --img_dir /path/to/AIGIQA2023_images \
  --backbone clip_mlp \
  --batch_size 8 \
  --epochs 10
```

### 5. Train on `LIVE` / `KADID-10k` / `CLIVE` (1 score, auto-detected)
```bash
python -m stage1_reimpl.train \
  --train_json MINT-IQA/KADID_train1.json \
  --val_json MINT-IQA/KADID_test1.json \
  --img_dir /path/to/KADID_images \
  --backbone clip_mlp \
  --batch_size 8 \
  --epochs 10
```

### 6. Batch inference (single image, folder, or JSON)
```bash
python -m stage1_reimpl.batch_infer \
  --input /path/to/folder_of_images \
  --checkpoint outputs/stage1/best.pt \
  --backbone clip_mlp \
  --batch_size 8 \
  --output predictions.csv
```
