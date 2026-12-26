"""Smoke test for stage1_reimpl.

Runs immediately using only stdlib + numpy + scipy + PIL:
  1. Verifies dataset parsing across ALL JSON schemas in MINT-IQA/
     (AIGIQA2023+, LIVE, KADID-10k, CLIVE) including deduplication checks.
  2. Verifies image preprocessing shape/range/dtype on MINT-IQA/0.png.
  3. Verifies masked correlation metrics (perfect, reversed, constant arrays).
  4. If PyTorch is installed, also runs end-to-end training & batched inference
     with the lightweight 'dummy' backbone.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset import collect_inference_items, parse_records, pil_preprocess_numpy, simple_hash_tokenize
from .metrics import evaluate_predictions, safe_correlations

ROOT = Path(__file__).resolve().parent.parent
MINT_DIR = ROOT / "MINT-IQA"


def test_all_json_schemas() -> None:
    print("=== 1. JSON Schema & Deduplication Check ===")
    datasets = [
        ("AIGIQA2023.json", "multi_score"),
        ("mytraindict_llm.json", "multi_score"),
        ("mytestdict_llm.json", "multi_score"),
        ("LIVE_train.json", "single_score"),
        ("LIVE_test.json", "single_score"),
        ("KADID_train1.json", "single_score"),
        ("KADID_test1.json", "single_score"),
        ("CLIVE_train1.json", "single_score"),
        ("CLIVE_test1.json", "single_score"),
    ]
    for filename, expected_mode in datasets:
        path = MINT_DIR / filename
        assert path.exists(), f"Missing dataset file: {path}"
        dedup_recs, detected = parse_records(path, MINT_DIR, mode="auto", deduplicate=True)
        raw_recs, _ = parse_records(path, MINT_DIR, mode="auto", deduplicate=False)
        assert detected == expected_mode, f"{filename}: expected {expected_mode}, got {detected}"
        assert len(dedup_recs) > 0, f"{filename} produced 0 records"

        sample = dedup_recs[0]
        if expected_mode == "multi_score":
            assert sample.score_mask == (1.0, 1.0, 1.0), f"{filename}: wrong mask {sample.score_mask}"
        else:
            assert sample.score_mask == (1.0, 0.0, 0.0), f"{filename}: wrong mask {sample.score_mask}"

        print(f"  OK {filename:24s} | mode={detected:12s} | raw={len(raw_recs):5d} | dedup={len(dedup_recs):5d}")


def test_preprocessing_and_tokenizer() -> None:
    print("\n=== 2. Image Preprocessing & Tokenization Check ===")
    sample_img = MINT_DIR / "0.png"
    assert sample_img.exists(), f"Missing sample image: {sample_img}"
    with Image.open(sample_img) as im:
        arr = pil_preprocess_numpy(im, image_size=224)
    assert arr.shape == (3, 224, 224), f"Unexpected shape: {arr.shape}"
    assert arr.dtype == np.float32, f"Unexpected dtype: {arr.dtype}"
    assert np.isfinite(arr).all(), "Non-finite values in preprocessed tensor!"
    print(f"  OK 0.png -> shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.3f}, max={arr.max():.3f}")

    ids, mask = simple_hash_tokenize("a corgi playing in the park", max_len=77)
    assert ids.shape == (77,) and mask.shape == (77,)
    assert int(mask.sum()) == 6
    print(f"  OK dummy tokenize -> ids={ids.shape}, active_tokens={int(mask.sum())}")

    items = collect_inference_items(sample_img, default_prompt="a corgi")
    assert len(items) == 1
    print(f"  OK collect_inference_items(0.png) -> {items}")


def test_metrics() -> None:
    print("\n=== 3. Correlation Metrics Check ===")
    perfect = safe_correlations([1, 2, 3, 4, 5], [10, 20, 30, 40, 50])
    assert abs(perfect["srocc"] - 1.0) < 1e-9
    assert abs(perfect["plcc"] - 1.0) < 1e-9
    assert abs(perfect["krocc"] - 1.0) < 1e-9

    reversed_corr = safe_correlations([1, 2, 3, 4], [4, 3, 2, 1])
    assert abs(reversed_corr["srocc"] + 1.0) < 1e-9

    const_corr = safe_correlations([1, 1, 1], [1, 2, 3])
    assert np.isnan(const_corr["srocc"])

    # Masked evaluation (single-score dataset: only column 0 active)
    y_true = np.array([[0.2, 0.0, 0.0], [0.5, 0.0, 0.0], [0.9, 0.0, 0.0]])
    y_pred = np.array([[0.25, 0.9, 0.1], [0.55, 0.2, 0.8], [0.95, 0.5, 0.5]])
    mask = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.float32)
    res = evaluate_predictions(y_true, y_pred, mask)
    assert list(res["per_perspective"].keys()) == ["quality"]
    assert abs(res["mean_srocc"] - 1.0) < 1e-9
    print(f"  OK perfect/reversed/constant/masked metrics verified (masked mean_srocc={res['mean_srocc']:.2f})")


def test_torch_end_to_end() -> None:
    print("\n=== 4. PyTorch End-to-End Smoke Test ===")
    try:
        import torch  # noqa: F401
    except ImportError:
        print("  SKIPPED: PyTorch is not installed in this Python environment.")
        print("  To run this check later: pip install torch && python -m stage1_reimpl.test_smoke")
        return

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "run"
        pred_csv = Path(tmp) / "preds.csv"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "stage1_reimpl.train",
                "--train_json",
                str(MINT_DIR / "mytraindict_llm.json"),
                "--val_json",
                str(MINT_DIR / "mytestdict_llm.json"),
                "--img_dir",
                str(MINT_DIR),
                "--backbone",
                "dummy",
                "--allow_missing_images",
                "--max_samples",
                "16",
                "--batch_size",
                "4",
                "--epochs",
                "2",
                "--output_dir",
                str(out_dir),
            ],
            check=True,
            cwd=str(ROOT),
        )
        ckpt = out_dir / "best.pt"
        assert ckpt.exists(), "Checkpoint was not saved!"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "stage1_reimpl.batch_infer",
                "--input",
                str(MINT_DIR / "mytestdict_llm.json"),
                "--img_dir",
                str(MINT_DIR),
                "--checkpoint",
                str(ckpt),
                "--backbone",
                "dummy",
                "--allow_missing_images",
                "--batch_size",
                "4",
                "--output",
                str(pred_csv),
            ],
            check=True,
            cwd=str(ROOT),
        )
        assert pred_csv.exists(), "Predictions CSV was not saved!"
        print("  OK PyTorch train + batch_infer smoke test passed!")


def main() -> None:
    test_all_json_schemas()
    test_preprocessing_and_tokenizer()
    test_metrics()
    test_torch_end_to_end()
    print("\nALL AVAILABLE SMOKE TESTS PASSED.")


if __name__ == "__main__":
    main()
