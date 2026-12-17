"""Layer 2: CLIP and pooled YOLO backbone image embedders with disk caching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


class ImageEmbedder:
    """CLIP image embeddings, L2-normalised. Cache results per week on disk."""

    def __init__(self, name: str = "openai/clip-vit-base-patch32", device: str | None = None):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(name)

    @torch.no_grad()
    def embed(self, paths: list[Path], batch_size: int = 32) -> np.ndarray:
        """Compute L2-normalised CLIP embeddings for image paths."""
        if not paths:
            return np.empty((0, 512), dtype=np.float32)
        out = []
        for i in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + batch_size]]
            x = self.proc(images=imgs, return_tensors="pt").to(self.device)
            f = self.model.get_image_features(**x)
            out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(out, axis=0)


class YoloBackboneEmbedder:
    """Pooled YOLO backbone feature embeddings (T-4.4), L2-normalised."""

    def __init__(self, weights: str = "yolo26n.pt", imgsz: int = 320, device: str | None = None):
        from ultralytics import YOLO

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.imgsz = imgsz
        self.yolo = YOLO(weights)
        self.torch_model = self.yolo.model.to(self.device).eval()

    @torch.no_grad()
    def embed(self, paths: list[Path], batch_size: int = 16) -> np.ndarray:
        """Hook the backbone output (layer 9 / SPPF) and global-average-pool it."""
        if not paths:
            return np.empty((0, 1), dtype=np.float32)

        captured: list[torch.Tensor] = []

        def hook(_module, _inp, output):
            feat = output[0] if isinstance(output, (tuple, list)) else output
            pooled = torch.nn.functional.adaptive_avg_pool2d(feat, 1).flatten(1)
            captured.append(torch.nn.functional.normalize(pooled, dim=-1).cpu())

        # Backbone typically ends before the Neck/Detect head (index ~9 in Ultralytics YAML)
        backbone_idx = min(9, len(self.torch_model.model) - 2)
        handle = self.torch_model.model[backbone_idx].register_forward_hook(hook)
        try:
            for i in range(0, len(paths), batch_size):
                batch_tensors = []
                for p in paths[i : i + batch_size]:
                    im = Image.open(p).convert("RGB").resize((self.imgsz, self.imgsz))
                    arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
                    batch_tensors.append(torch.from_numpy(arr))
                x = torch.stack(batch_tensors, dim=0).to(self.device)
                _ = self.torch_model(x)
        finally:
            handle.remove()
        return torch.cat(captured, dim=0).numpy()


def embed_with_cache(
    paths: list[Path],
    cache_path: Path,
    embedder: ImageEmbedder | YoloBackboneEmbedder,
) -> np.ndarray:
    """Load cached embeddings if present; otherwise compute and save to cache_path."""
    if cache_path.exists():
        arr = np.load(cache_path)
        if len(arr) == len(paths):
            return arr
    arr = embedder.embed(paths)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, arr)
    return arr
