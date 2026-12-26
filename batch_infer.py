"""Batched inference script for MINT-IQA Stage 1.

Fixes the single-image-only limitation of MINT-IQA/inference.py:
- Supports a single image path, a folder of images, OR a JSON manifest
- Processes images in configurable batches via PyTorch DataLoader
- Prints readable scores (Quality, Authenticity, Correspondence) and saves CSV/JSON

Examples:
    # Single image
    python -m stage1_reimpl.batch_infer --input MINT-IQA/0.png --prompt "a corgi" --backbone dummy

    # Whole folder (batch size 8)
    python -m stage1_reimpl.batch_infer --input path/to/images --batch_size 8 --output preds.csv

    # JSON manifest (uses each row's prompt automatically)
    python -m stage1_reimpl.batch_infer --input MINT-IQA/mytestdict_llm.json --img_dir path/to/imgs --output preds.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

from .config import build_infer_parser, resolve_device
from .dataset import build_tokenizer_fn, collect_inference_items, create_inference_dataset
from .model import build_stage1_model


def save_results(results: List[Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix == ".json":
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    else:
        fieldnames = ["img_path", "prompt", "quality", "authenticity", "correspondence"]
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
    print(f"Saved {len(results)} predictions to {output_path}")


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    args = build_infer_parser().parse_args()
    device = torch.device(resolve_device(args.device))

    items = collect_inference_items(args.input, img_dir=args.img_dir, default_prompt=args.prompt)
    print(f"Device: {device} | Images: {len(items)} | Batch size: {args.batch_size}")

    tokenizer_fn = build_tokenizer_fn(
        backbone=args.backbone,
        clip_model=args.clip_model,
        bert_tokenizer=args.bert_tokenizer,
        max_len=args.max_len,
    )
    dataset = create_inference_dataset(
        items,
        tokenizer_fn=tokenizer_fn,
        image_size=args.image_size,
        allow_missing_images=args.allow_missing_images,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_stage1_model(
        backbone=args.backbone,
        clip_model=args.clip_model,
        blip2_model=args.blip2_model,
        freeze_backbone=True,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        mint_repo_dir=args.mint_repo_dir,
        bert_tokenizer=args.bert_tokenizer,
        fix_rate=args.fix_rate,
    ).to(device)

    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        state = ckpt.get("model_state_dict", ckpt)
        msg = model.load_state_dict(state, strict=False)
        print(f"Loaded checkpoint {args.checkpoint} ({msg})")
    else:
        print("Warning: no --checkpoint supplied (running with freshly initialized heads).")

    model.eval()
    scale = 100.0 if args.scale_100 else 1.0
    results: List[Dict[str, object]] = []

    with torch.no_grad():
        for batch in loader:
            img = batch["img"].to(device)  # [B, 3, H, W]
            input_ids = batch["input_ids"].to(device)  # [B, L]
            attention_mask = batch["attention_mask"].to(device)  # [B, L]

            preds = model(img, input_ids, attention_mask).detach().cpu().numpy() * scale  # [B, 3]
            for i in range(preds.shape[0]):
                row = {
                    "img_path": batch["img_path"][i],
                    "prompt": batch["prompt"][i],
                    "quality": round(float(preds[i, 0]), 4),
                    "authenticity": round(float(preds[i, 1]), 4),
                    "correspondence": round(float(preds[i, 2]), 4),
                }
                results.append(row)
                print(
                    f"{Path(row['img_path']).name:20s} | "
                    f"Q={row['quality']:7.2f} | A={row['authenticity']:7.2f} | C={row['correspondence']:7.2f} | "
                    f"prompt={row['prompt']!r}"
                )

    if args.output:
        save_results(results, Path(args.output))


if __name__ == "__main__":
    main()
