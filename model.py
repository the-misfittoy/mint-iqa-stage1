"""Clean Stage 1 scoring model for MINT-IQA.

Fixes two flaws in the original repository:
1. Nonlinear regression heads: original `quality_regression` in MINT_Qformers.py
   stacked two nn.Linear layers with NO activation function (mathematically equal
   to a single linear layer). We add GELU + Dropout between layers.
2. Safe batch unpacking helper (`unpack_mint_batch`) fixing the NameError bug in
   original MINT-IQA/models/MINTIQA.py lines 73-78, where tq_ids/ti_ids/to_ids
   were used without first being extracted from `batch_data`.

Three swappable backbones:
  - 'dummy': tiny CNN + Embedding encoder for instant CPU smoke tests (no downloads)
  - 'clip_mlp': HuggingFace CLIPModel + feature fusion + 3 nonlinear heads (recommended baseline)
  - 'mint_qformer': wrapper around original MINTqformer1 (with fixed nonlinear heads)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional


def unpack_mint_batch(batch_data: Dict[str, object], device) -> Dict[str, object]:
    """Fixed batch-unpacking helper corresponding to MINT-IQA/models/MINTIQA.py:encode_pair.

    The original code forgot to extract tq_ids, tq_mask, ti_ids, ti_mask, to_ids, to_mask
    from `batch_data`, causing a NameError at runtime.
    """
    required_seq_keys = ("text_ids", "text_mask", "tq_ids", "tq_mask", "ti_ids", "ti_mask", "to_ids", "to_mask")
    unpacked = {}
    for key in required_seq_keys:
        if key not in batch_data:
            raise KeyError(f"Missing required key '{key}' in batch_data.")
        tensor = batch_data[key]
        unpacked[key] = tensor.view(tensor.shape[0], -1).to(device)

    unpacked["img"] = batch_data["img"].to(device)
    for mos_key in ("moz1", "moz2", "moz3"):
        if mos_key in batch_data:
            unpacked[mos_key] = batch_data[mos_key].to(device)
    return unpacked


def build_stage1_model(
    backbone: str = "clip_mlp",
    clip_model: str = "openai/clip-vit-base-patch32",
    freeze_backbone: bool = True,
    hidden_dim: int = 128,
    dropout: float = 0.1,
    mint_repo_dir: Optional[str] = None,
    fix_rate: float = 0.6,
):
    """Instantiate a Stage 1 multi-perspective scoring model returning shape [B, 3]."""
    import torch
    import torch.nn as nn

    class NonlinearRegressionHead(nn.Module):
        """Fixed 2-layer MLP head with GELU activation and Dropout."""

        def __init__(self, in_dim: int, hidden: int, drop: float) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(hidden, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1)

    class ThreePerspectiveHeads(nn.Module):
        """Outputs (quality, authenticity, correspondence) scores of shape [B, 3]."""

        def __init__(self, in_dim: int, hidden: int, drop: float) -> None:
            super().__init__()
            self.quality = NonlinearRegressionHead(in_dim, hidden, drop)
            self.authenticity = NonlinearRegressionHead(in_dim, hidden, drop)
            self.correspondence = NonlinearRegressionHead(in_dim, hidden, drop)

        def forward(self, fused: torch.Tensor) -> torch.Tensor:
            s1 = self.quality(fused)
            s2 = self.authenticity(fused)
            s3 = self.correspondence(fused)
            return torch.stack([s1, s2, s3], dim=-1)  # [B, 3]

    class DummyStage1Model(nn.Module):
        """Tiny dependency-free model for fast CPU smoke tests and debugging."""

        def __init__(self, hidden: int, drop: float, vocab_size: int = 4096, feat_dim: int = 64) -> None:
            super().__init__()
            self.img_encoder = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=5, stride=4, padding=2),
                nn.GELU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(32, feat_dim),
                nn.GELU(),
            )
            self.txt_embed = nn.Embedding(vocab_size, feat_dim, padding_idx=0)
            self.heads = ThreePerspectiveHeads(feat_dim * 2, hidden, drop)

        def forward(self, img: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            v = self.img_encoder(img)  # [B, feat_dim]
            t_all = self.txt_embed(input_ids)  # [B, L, feat_dim]
            mask = attention_mask.unsqueeze(-1).float()
            denom = mask.sum(dim=1).clamp_min(1.0)
            t = (t_all * mask).sum(dim=1) / denom  # [B, feat_dim]
            fused = torch.cat([v, t], dim=-1)  # [B, 2*feat_dim]
            return self.heads(fused)  # [B, 3]

    class ClipMLPStage1Model(nn.Module):
        """Clean Stage 1 baseline: CLIP vision+text encoders fused into 3 nonlinear heads."""

        def __init__(self, model_name: str, freeze: bool, hidden: int, drop: float) -> None:
            super().__init__()
            from transformers import CLIPModel

            self.clip = CLIPModel.from_pretrained(model_name)
            if freeze:
                for p in self.clip.parameters():
                    p.requires_grad = False
            proj_dim = self.clip.config.projection_dim
            # Fuse: [image_emb, text_emb, elementwise product] -> captures alignment + visual quality
            self.heads = ThreePerspectiveHeads(proj_dim * 3, hidden, drop)

        @staticmethod
        def _unwrap_feature_tensor(out: object, projection=None) -> torch.Tensor:
            """Extract projected [B, D] tensor across transformers v4 (Tensor) and v5 (ModelOutput)."""
            if isinstance(out, torch.Tensor):
                return out
            feat = getattr(out, "pooler_output", None)
            if feat is None:
                feat = out[0]
            if projection is not None and feat.shape[-1] != projection.out_features:
                feat = projection(feat)
            return feat

        def forward(self, img: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            img_out = self.clip.get_image_features(pixel_values=img)  # [B, D] or BaseModelOutputWithPooling
            txt_out = self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)  # [B, D] or ModelOutput
            img_feat = self._unwrap_feature_tensor(img_out, getattr(self.clip, "visual_projection", None))
            txt_feat = self._unwrap_feature_tensor(txt_out, getattr(self.clip, "text_projection", None))
            # L2-normalize before fusion so scale matches cosine similarity geometry
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            fused = torch.cat([img_feat, txt_feat, img_feat * txt_feat], dim=-1)  # [B, 3D]
            return self.heads(fused)  # [B, 3]

    class MintQformerStage1Wrapper(nn.Module):
        """Wraps original MINT-IQA/models/MINT_Qformers.py:MINTqformer1 with fixed nonlinear heads."""

        def __init__(self, repo_dir: str, hidden: int, drop: float, rate: float) -> None:
            super().__init__()
            repo_path = Path(repo_dir).resolve()
            if str(repo_path) not in sys.path:
                sys.path.insert(0, str(repo_path))
            # Original MINT_Qformers reads `opts.fix_rate` globally; ensure attribute exists.
            import config.options as orig_opts

            orig_opts.opts.fix_rate = rate
            from models.MINT_Qformers import MINTqformer1

            self.qformer1 = MINTqformer1()
            q_hidden = self.qformer1.Qformer.config.hidden_size
            # Replace linear-only heads with fixed nonlinear GELU+Dropout heads
            self.heads = ThreePerspectiveHeads(q_hidden, hidden, drop)

        def forward(self, img: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            _, _, _, vl_embeddings = self.qformer1.forward_3score(
                image=img,
                text_ids=input_ids,
                text_mask=attention_mask,
            )  # vl_embeddings: [B, 32, hidden_size]
            pooled = vl_embeddings.mean(dim=1)  # [B, hidden_size]
            return self.heads(pooled)  # [B, 3]

    if backbone == "dummy":
        return DummyStage1Model(hidden=hidden_dim, drop=dropout)
    if backbone == "clip_mlp":
        return ClipMLPStage1Model(model_name=clip_model, freeze=freeze_backbone, hidden=hidden_dim, drop=dropout)
    if backbone == "mint_qformer":
        if not mint_repo_dir:
            mint_repo_dir = str(Path(__file__).resolve().parent.parent / "MINT-IQA")
        return MintQformerStage1Wrapper(repo_dir=mint_repo_dir, hidden=hidden_dim, drop=dropout, rate=fix_rate)

    raise ValueError(f"Unknown backbone: {backbone}")
