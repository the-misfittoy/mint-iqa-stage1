"""Unified dataset & preprocessing pipeline for MINT-IQA Stage 1.

Supports BOTH dataset schemas found in MINT-IQA/:
1. Multi-perspective (AIGIQA2023+): {"img", "prompt", "moz1", "moz2", "moz3", ...}
   -> targets = [moz1, moz2, moz3], score_mask = [1.0, 1.0, 1.0]
2. Single-score traditional IQA (LIVE, KADID-10k, CLIVE): {"img", "prompt", "moz1"}
   -> targets = [moz1, 0.0, 0.0], score_mask = [1.0, 0.0, 0.0]

Also provides:
- `parse_records()` (pure Python, works even without torch installed)
- Automatic deduplication for JSONs like AIGIQA2023.json (4 Q&A rows per image)
- `InferenceImageDataset` for single-image, folder, or JSON-manifest batch inference
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .config import CLIP_MEAN, CLIP_STD, DEFAULT_IMAGE_SIZE, DEFAULT_MAX_LEN

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}


@dataclass
class IQARecord:
    """Normalized metadata record across AIGIQA2023+, LIVE, KADID-10k, CLIVE."""

    img_rel: str
    img_path: str
    prompt: str
    targets: Tuple[float, float, float]  # (quality, authenticity, correspondence)
    score_mask: Tuple[float, float, float]  # 1.0 where ground-truth score exists, else 0.0
    record_id: str = ""


def parse_records(
    json_path: str | Path,
    img_dir: str | Path,
    mode: str = "auto",
    deduplicate: bool = True,
    max_samples: Optional[int] = None,
) -> Tuple[List[IQARecord], str]:
    """Load and normalize any MINT-IQA JSON file into a list of `IQARecord`.

    Returns:
        (records, detected_mode) where detected_mode is 'multi_score' or 'single_score'.
    """
    json_path = Path(json_path)
    img_dir = Path(img_dir)

    with open(json_path, "r", encoding="utf-8") as f:
        raw_items = json.load(f)

    if not isinstance(raw_items, list):
        raise ValueError(f"Expected a JSON list in {json_path}, got {type(raw_items).__name__}.")

    if mode == "auto":
        has_multi = any("moz2" in item and "moz3" in item for item in raw_items[:20])
        detected_mode = "multi_score" if has_multi else "single_score"
    else:
        detected_mode = mode

    records: List[IQARecord] = []
    seen_imgs = set()

    for idx, item in enumerate(raw_items):
        img_rel = str(item["img"])
        if deduplicate and img_rel in seen_imgs:
            continue
        seen_imgs.add(img_rel)

        # Prompt defaults to empty string for traditional IQA datasets (LIVE/KADID/CLIVE)
        prompt = str(item.get("prompt", "") or "")
        record_id = str(item.get("id", idx))

        # Quality score (moz1) is always present
        moz1 = float(item["moz1"])
        if detected_mode == "multi_score" and "moz2" in item and "moz3" in item:
            moz2 = float(item["moz2"])
            moz3 = float(item["moz3"])
            targets = (moz1, moz2, moz3)
            score_mask = (1.0, 1.0, 1.0)
        else:
            # Traditional datasets only label overall quality (moz1).
            # Mask moz2/moz3 to 0.0 so loss and correlation metrics ignore them.
            targets = (moz1, 0.0, 0.0)
            score_mask = (1.0, 0.0, 0.0)

        records.append(
            IQARecord(
                img_rel=img_rel,
                img_path=str(img_dir / img_rel),
                prompt=prompt,
                targets=targets,
                score_mask=score_mask,
                record_id=record_id,
            )
        )

        if max_samples is not None and len(records) >= max_samples:
            break

    return records, detected_mode


def pil_preprocess_numpy(pil_image: Image.Image, image_size: int = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """CLIP-compatible preprocessing in pure PIL + NumPy (no torchvision required).

    Steps (identical to original MINT-IQA _transform):
      1. Convert to RGB (handles RGBA PNGs / grayscale BMPs)
      2. Resize shorter side to `image_size` using bicubic interpolation
      3. Center-crop to `image_size x image_size`
      4. Scale pixels to [0, 1] and transpose HWC -> CHW: shape [3, H, W]
      5. Normalize with CLIP mean/std
    """
    image = pil_image.convert("RGB")
    w, h = image.size
    if w == 0 or h == 0:
        raise ValueError("Encountered empty image with zero dimension.")

    # Resize shorter side to image_size, preserving aspect ratio
    if w < h:
        new_w = image_size
        new_h = max(image_size, int(round(h * image_size / w)))
    else:
        new_h = image_size
        new_w = max(image_size, int(round(w * image_size / h)))
    image = image.resize((new_w, new_h), Image.Resampling.BICUBIC)

    # Center crop to square (image_size, image_size)
    left = (new_w - image_size) // 2
    top = (new_h - image_size) // 2
    image = image.crop((left, top, left + image_size, top + image_size))

    # Convert to float32 tensor [3, H, W] normalized with CLIP stats
    arr = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.array(CLIP_MEAN, dtype=np.float32)
    std = np.array(CLIP_STD, dtype=np.float32)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(arr)


def load_image_safe(img_path: str, allow_missing: bool = False, seed: int = 0) -> Image.Image:
    """Open an image file, or generate a deterministic dummy RGB image if allowed."""
    p = Path(img_path)
    if p.exists():
        with Image.open(p) as im:
            return im.convert("RGB")
    if allow_missing:
        rng = np.random.default_rng(abs(hash(img_path) + seed) % (2**32))
        arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
        return Image.fromarray(arr, mode="RGB")
    raise FileNotFoundError(
        f"Image not found: {img_path}\n"
        "Download the dataset images and pass --img_dir, or use --allow_missing_images for dry-run tests."
    )


def simple_hash_tokenize(text: str, max_len: int = DEFAULT_MAX_LEN, vocab_size: int = 4096) -> Tuple[np.ndarray, np.ndarray]:
    """Dependency-free whitespace tokenizer used only by the 'dummy' smoke-test backbone."""
    tokens = text.lower().strip().split()
    input_ids = np.zeros((max_len,), dtype=np.int64)
    attention_mask = np.zeros((max_len,), dtype=np.int64)
    for i, tok in enumerate(tokens[:max_len]):
        # Reserve 0 for padding
        input_ids[i] = (sum(ord(c) * (j + 1) for j, c in enumerate(tok)) % (vocab_size - 1)) + 1
        attention_mask[i] = 1
    return input_ids, attention_mask


def collect_inference_items(
    input_path: str | Path,
    img_dir: Optional[str | Path] = None,
    default_prompt: str = "",
) -> List[Tuple[str, str]]:
    """Collect (img_path, prompt) pairs from a single image, folder, or JSON manifest."""
    p = Path(input_path)
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
        return [(str(p), default_prompt)]

    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
        if not files:
            raise ValueError(f"No images found in folder: {p}")
        return [(str(f), default_prompt) for f in files]

    if p.is_file() and p.suffix.lower() == ".json":
        base_dir = Path(img_dir) if img_dir else p.parent
        records, _ = parse_records(p, base_dir, deduplicate=True)
        return [(r.img_path, r.prompt or default_prompt) for r in records]

    raise ValueError(f"Unsupported --input path: {p}. Pass an image file, folder, or .json manifest.")


def _make_torch_tokenizer_fn(tokenizer, max_len: int):
    """Wrap a HuggingFace tokenizer into a uniform callable returning (ids, mask) tensors."""
    import torch

    def tokenize(text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)

    return tokenize


def build_tokenizer_fn(backbone: str, clip_model: str, bert_tokenizer: str, max_len: int):
    """Return a callable: prompt (str) -> (input_ids [L], attention_mask [L])."""
    import torch

    if backbone == "dummy":
        def dummy_tok(text: str):
            ids, mask = simple_hash_tokenize(text, max_len=max_len)
            return torch.from_numpy(ids), torch.from_numpy(mask)

        return dummy_tok

    if backbone == "clip_mlp":
        from transformers import CLIPTokenizer

        tok = CLIPTokenizer.from_pretrained(clip_model)
        return _make_torch_tokenizer_fn(tok, max_len=max_len)

    if backbone == "blip2_qformer":
        from transformers import BertTokenizer

        tok = BertTokenizer.from_pretrained(bert_tokenizer)
        return _make_torch_tokenizer_fn(tok, max_len=max_len)

    if backbone == "mint_qformer":
        from transformers import BertTokenizer

        tok = BertTokenizer.from_pretrained(bert_tokenizer)
        tok.add_special_tokens({"bos_token": "[DEC]"})
        tok.add_special_tokens({"additional_special_tokens": ["[ENC]"]})
        tok.enc_token_id = tok.additional_special_tokens_ids[0]
        return _make_torch_tokenizer_fn(tok, max_len=max_len)

    raise ValueError(f"Unknown backbone: {backbone}")


def create_stage1_dataset(
    records: Sequence[IQARecord],
    tokenizer_fn,
    image_size: int = DEFAULT_IMAGE_SIZE,
    allow_missing_images: bool = False,
):
    """Build a PyTorch Dataset from `IQARecord` entries.

    Each item returns:
      - 'img': FloatTensor [3, H, W]
      - 'input_ids': LongTensor [L]
      - 'attention_mask': LongTensor [L]
      - 'targets': FloatTensor [3]   -> (quality, authenticity, correspondence)
      - 'score_mask': FloatTensor [3] -> 1.0 if ground-truth exists, else 0.0
      - 'img_path': str
      - 'prompt': str
    """
    import torch
    from torch.utils.data import Dataset

    class IQAStage1Dataset(Dataset):
        def __init__(self) -> None:
            self.records = list(records)

        def __len__(self) -> int:
            return len(self.records)

        def __getitem__(self, idx: int) -> Dict[str, object]:
            rec = self.records[idx]
            pil_img = load_image_safe(rec.img_path, allow_missing=allow_missing_images, seed=idx)
            img_tensor = torch.from_numpy(pil_preprocess_numpy(pil_img, image_size=image_size))
            input_ids, attention_mask = tokenizer_fn(rec.prompt)
            return {
                "img": img_tensor,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "targets": torch.tensor(rec.targets, dtype=torch.float32),
                "score_mask": torch.tensor(rec.score_mask, dtype=torch.float32),
                "img_path": rec.img_path,
                "prompt": rec.prompt,
            }

    return IQAStage1Dataset()


def create_inference_dataset(
    items: Sequence[Tuple[str, str]],
    tokenizer_fn,
    image_size: int = DEFAULT_IMAGE_SIZE,
    allow_missing_images: bool = False,
):
    """Build a PyTorch Dataset for batched inference over (img_path, prompt) pairs."""
    import torch
    from torch.utils.data import Dataset

    class InferenceImageDataset(Dataset):
        def __init__(self) -> None:
            self.items = list(items)

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> Dict[str, object]:
            img_path, prompt = self.items[idx]
            pil_img = load_image_safe(img_path, allow_missing=allow_missing_images, seed=idx)
            img_tensor = torch.from_numpy(pil_preprocess_numpy(pil_img, image_size=image_size))
            input_ids, attention_mask = tokenizer_fn(prompt)
            return {
                "img": img_tensor,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "img_path": img_path,
                "prompt": prompt,
            }

    return InferenceImageDataset()
