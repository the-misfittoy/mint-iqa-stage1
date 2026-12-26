"""Clean CLI configuration for MINT-IQA Stage 1.

Replaces hardcoded author paths (/DATA/DATA3/wjr/...) and hardcoded GPU IDs
(cuda:2 / cuda:1) found in the original MINT-IQA/config/options.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

# Standard CLIP normalization constants (same as original MINT-IQA)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

DEFAULT_IMAGE_SIZE = 224
DEFAULT_MAX_LEN = 77  # Raised from 35 in original inference.py to avoid truncating modern prompts


def resolve_device(device_arg: str = "auto") -> str:
    """Resolve 'auto' to 'cuda:0' if available, else 'cpu'."""
    if device_arg != "auto":
        return device_arg
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def build_train_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train MINT-IQA Stage 1 (multi-perspective or single-score IQA).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data paths (no hardcoded author directories!)
    parser.add_argument("--train_json", type=str, required=True, help="Path to training JSON file.")
    parser.add_argument("--val_json", type=str, default=None, help="Path to validation JSON file.")
    parser.add_argument("--img_dir", type=str, required=True, help="Root directory containing images.")
    parser.add_argument("--output_dir", type=str, default="outputs/stage1", help="Where to save checkpoints and logs.")

    # Dataset mode
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "multi_score", "single_score"],
        help=(
            "'multi_score' for AIGIQA2023+ (moz1/moz2/moz3), "
            "'single_score' for LIVE/KADID-10k/CLIVE (moz1 only), "
            "'auto' detects from JSON records."
        ),
    )
    parser.add_argument(
        "--deduplicate",
        action="store_true",
        default=True,
        help="Deduplicate repeated image entries (e.g., AIGIQA2023.json has 4 Q&A rows per image).",
    )
    parser.add_argument(
        "--no_deduplicate",
        dest="deduplicate",
        action="store_false",
        help="Keep all rows from the JSON even if image paths repeat.",
    )
    parser.add_argument(
        "--allow_missing_images",
        action="store_true",
        help="If set, generate a deterministic dummy RGB image when an image file is missing (for dry-run tests only).",
    )

    # Model settings
    parser.add_argument(
        "--backbone",
        type=str,
        default="clip_mlp",
        choices=["dummy", "clip_mlp", "blip2_qformer", "mint_qformer"],
        help=(
            "'dummy': tiny CNN+embedding for fast CPU smoke tests; "
            "'clip_mlp': lightweight CLIP + nonlinear MLP heads (fast baseline); "
            "'blip2_qformer': exact MINTqformer1 architecture (EVA-CLIP-g + BLIP-2 Q-Former) via native HuggingFace (no LAVIS!); "
            "'mint_qformer': legacy wrapper around original MINT-IQA MINTqformer1 (requires LAVIS)."
        ),
    )
    parser.add_argument(
        "--blip2_model",
        type=str,
        default="Salesforce/blip2-itm-vit-g",
        help="HuggingFace BLIP-2 ITM model ID used when --backbone blip2_qformer.",
    )
    parser.add_argument(
        "--clip_model",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="HuggingFace model ID used when --backbone clip_mlp.",
    )
    parser.add_argument("--freeze_backbone", action="store_true", default=True, help="Freeze pretrained encoder weights.")
    parser.add_argument("--unfreeze_backbone", dest="freeze_backbone", action="store_false", help="Fine-tune encoder weights.")
    parser.add_argument("--hidden_dim", type=int, default=128, help="Hidden dimension of each nonlinear regression head.")
    parser.add_argument("--dropout", type=float, default=0.1, help="Dropout inside regression heads.")
    parser.add_argument("--image_size", type=int, default=DEFAULT_IMAGE_SIZE, help="Square input image size.")
    parser.add_argument("--max_len", type=int, default=DEFAULT_MAX_LEN, help="Maximum prompt token length.")

    # Optional MINT Q-Former specific args (only used when --backbone mint_qformer)
    parser.add_argument("--mint_repo_dir", type=str, default=str(Path(__file__).resolve().parent.parent / "MINT-IQA"))
    parser.add_argument("--bert_tokenizer", type=str, default="bert-base-uncased")
    parser.add_argument("--fix_rate", type=float, default=0.6)

    # Training settings
    parser.add_argument("--batch_size", type=int, default=8, help="Images per batch.")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=1e-4, help="Initial learning rate for AdamW.")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="AdamW weight decay.")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader workers (keep 0 on Windows CPU).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--device", type=str, default="auto", help="'auto', 'cpu', 'cuda:0', etc.")
    parser.add_argument("--amp", action="store_true", help="Enable FP16 mixed precision on CUDA to halve VRAM and speed up EVA-CLIP-g.")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional cap on samples for quick debugging.")

    return parser


def build_infer_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batched inference for MINT-IQA Stage 1 (supports 1 image, a folder, or a JSON list).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to a single image file, a folder of images, or a JSON manifest.",
    )
    parser.add_argument(
        "--img_dir",
        type=str,
        default=None,
        help="Image root directory (required when --input is a JSON manifest with relative 'img' paths).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="",
        help="Default prompt used for single image or folder inference (ignored if JSON provides 'prompt').",
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained best.pt checkpoint.")
    parser.add_argument("--backbone", type=str, default="clip_mlp", choices=["dummy", "clip_mlp", "blip2_qformer", "mint_qformer"])
    parser.add_argument("--blip2_model", type=str, default="Salesforce/blip2-itm-vit-g")
    parser.add_argument("--clip_model", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--image_size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--max_len", type=int, default=DEFAULT_MAX_LEN)
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for inference.")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output", type=str, default=None, help="Optional output .csv or .json file path.")
    parser.add_argument("--scale_100", action="store_true", default=True, help="Multiply predicted scores by 100 for display.")
    parser.add_argument("--no_scale_100", dest="scale_100", action="store_false")
    parser.add_argument("--allow_missing_images", action="store_true")
    parser.add_argument("--mint_repo_dir", type=str, default=str(Path(__file__).resolve().parent.parent / "MINT-IQA"))
    parser.add_argument("--bert_tokenizer", type=str, default="bert-base-uncased")
    parser.add_argument("--fix_rate", type=float, default=0.6)
    return parser


def get_optional_path(path_str: Optional[str]) -> Optional[Path]:
    return Path(path_str) if path_str else None
