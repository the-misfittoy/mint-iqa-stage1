"""Clean training & validation script for MINT-IQA Stage 1.

Supports:
  - Multi-perspective training on AIGIQA2023+ (moz1, moz2, moz3 simultaneously!)
  - Single-score training on LIVE, KADID-10k, CLIVE (moz1 only, masked loss)
  - Auto GPU/CPU selection, AdamW + cosine LR schedule, gradient accumulation
  - Best-checkpoint saving based on mean validation SROCC (or lowest loss if no val correlation)

Example (dry-run CPU smoke test):
    python -m stage1_reimpl.train \\
        --train_json MINT-IQA/mytraindict_llm.json \\
        --val_json MINT-IQA/mytestdict_llm.json \\
        --img_dir MINT-IQA \\
        --backbone dummy \\
        --allow_missing_images \\
        --max_samples 16 \\
        --batch_size 4 \\
        --epochs 2
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .config import build_train_parser, resolve_device
from .dataset import build_tokenizer_fn, create_stage1_dataset, parse_records
from .metrics import evaluate_predictions, format_metrics, masked_l1_loss
from .model import build_stage1_model


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model,
    loader,
    device,
    optimizer=None,
    scheduler=None,
    accumulation_steps: int = 1,
    use_amp: bool = False,
    scaler=None,
) -> Tuple[float, Dict[str, object]]:
    """Run one training or evaluation epoch and return (mean_loss, correlation_metrics)."""
    import torch

    is_train = optimizer is not None
    model.train(is_train)
    amp_enabled = bool(use_amp and device.type == "cuda")

    total_loss = 0.0
    num_batches = 0
    all_targets = []
    all_preds = []
    all_masks = []

    if is_train:
        optimizer.zero_grad()

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for step, batch in enumerate(loader, start=1):
            img = batch["img"].to(device)  # [B, 3, H, W]
            input_ids = batch["input_ids"].to(device)  # [B, L]
            attention_mask = batch["attention_mask"].to(device)  # [B, L]
            targets = batch["targets"].to(device)  # [B, 3]
            score_mask = batch["score_mask"].to(device)  # [B, 3]

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                preds = model(img, input_ids, attention_mask)  # [B, 3]
                loss = masked_l1_loss(preds.float(), targets.float(), score_mask.float())

            if is_train:
                scaled_loss = loss / accumulation_steps
                if scaler is not None and amp_enabled:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                if step % accumulation_steps == 0 or step == len(loader):
                    if scaler is not None and amp_enabled:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()
                    optimizer.zero_grad()
                    if scheduler is not None:
                        scheduler.step()

            total_loss += float(loss.detach().cpu().item())
            num_batches += 1
            all_targets.append(targets.detach().float().cpu().numpy())
            all_preds.append(preds.detach().float().cpu().numpy())
            all_masks.append(score_mask.detach().float().cpu().numpy())

    mean_loss = total_loss / max(num_batches, 1)
    metrics = evaluate_predictions(
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_preds, axis=0),
        np.concatenate(all_masks, axis=0),
    )
    return mean_loss, metrics


def main() -> None:
    import torch
    from torch.utils.data import DataLoader

    args = build_train_parser().parse_args()
    set_seed(args.seed)
    device = torch.device(resolve_device(args.device))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    extra = f" | fix_rate={args.fix_rate}" if args.backbone in ("mint_qformer", "blip2_qformer") else ""
    print(f"Device: {device} | Backbone: {args.backbone}{extra} | Batch size: {args.batch_size} | AMP: {args.amp}")

    train_records, train_mode = parse_records(
        args.train_json,
        args.img_dir,
        mode=args.mode,
        deduplicate=args.deduplicate,
        max_samples=args.max_samples,
    )
    print(f"Loaded {len(train_records)} training records (detected mode: {train_mode})")

    tokenizer_fn = build_tokenizer_fn(
        backbone=args.backbone,
        clip_model=args.clip_model,
        bert_tokenizer=args.bert_tokenizer,
        max_len=args.max_len,
    )

    train_ds = create_stage1_dataset(
        train_records,
        tokenizer_fn=tokenizer_fn,
        image_size=args.image_size,
        allow_missing_images=args.allow_missing_images,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )

    val_loader = None
    if args.val_json:
        val_records, val_mode = parse_records(
            args.val_json,
            args.img_dir,
            mode=args.mode,
            deduplicate=args.deduplicate,
            max_samples=args.max_samples,
        )
        print(f"Loaded {len(val_records)} validation records (detected mode: {val_mode})")
        val_ds = create_stage1_dataset(
            val_records,
            tokenizer_fn=tokenizer_fn,
            image_size=args.image_size,
            allow_missing_images=args.allow_missing_images,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
        )

    model = build_stage1_model(
        backbone=args.backbone,
        clip_model=args.clip_model,
        blip2_model=args.blip2_model,
        freeze_backbone=args.freeze_backbone,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        mint_repo_dir=args.mint_repo_dir,
        bert_tokenizer=args.bert_tokenizer,
        fix_rate=args.fix_rate,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_trainable:,} trainable / {n_total:,} total")

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, (len(train_loader) + args.accumulation_steps - 1) // args.accumulation_steps)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs * steps_per_epoch),
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    best_score = -float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = run_epoch(
            model,
            train_loader,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
            accumulation_steps=args.accumulation_steps,
            use_amp=amp_enabled,
            scaler=scaler,
        )
        log_entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_metrics": train_metrics,
        }
        print(f"[Epoch {epoch}/{args.epochs}] Train Loss={train_loss:.4f} | {format_metrics(train_metrics)}")

        current_key = -train_loss
        if val_loader is not None:
            val_loss, val_metrics = run_epoch(model, val_loader, device=device, use_amp=amp_enabled)
            log_entry["val_loss"] = val_loss
            log_entry["val_metrics"] = val_metrics
            print(f"[Epoch {epoch}/{args.epochs}]   Val Loss={val_loss:.4f} | {format_metrics(val_metrics)}")
            if not np.isnan(val_metrics["mean_srocc"]):
                current_key = float(val_metrics["mean_srocc"])
            else:
                current_key = -val_loss

        history.append(log_entry)

        if current_key > best_score:
            best_score = current_key
            ckpt_path = output_dir / "best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "backbone": args.backbone,
                    "clip_model": args.clip_model,
                    "blip2_model": args.blip2_model,
                    "bert_tokenizer": args.bert_tokenizer,
                    "fix_rate": args.fix_rate,
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "image_size": args.image_size,
                    "max_len": args.max_len,
                    "model_state_dict": model.state_dict(),
                    "best_metric": best_score,
                },
                ckpt_path,
            )
            print(f"  -> Saved new best checkpoint to {ckpt_path}")

    with open(output_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Training complete. History saved to {output_dir / 'history.json'}")


if __name__ == "__main__":
    main()
