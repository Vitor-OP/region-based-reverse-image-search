"""Frozen pretrained 2D feature extraction (constraint 4: no retraining).

Extractor: torchvision ResNet50 V2 (ImageNet), frozen, eval mode, global
average pooled output (2048-d). Every region crop is resized to 224x224
(ignore aspect ratio - documented in DECISIONS.md) and ImageNet-normalized.
Outputs are L2-normalized so inner product == cosine similarity.
"""
import queue
import threading
from typing import Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
from torchvision import transforms as T
from torchvision.models import ResNet50_Weights, resnet50

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_image(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        img = Image.open(f).convert("RGB")
    return np.asarray(img)


class ResNet50Extractor:
    name = "resnet50-imagenet1k-v2"

    def __init__(self, device: Optional[str] = None, batch_size: int = 256,
                 prep_workers: int = 8):
        self.device = (device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.batch_size = batch_size
        weights = ResNet50_Weights.IMAGENET1K_V2
        model = resnet50(weights=weights)
        model.fc = torch.nn.Identity()   # keep pooled 2048-d features
        model.eval().to(self.device)
        for p in model.parameters():     # frozen: constraint 4
            p.requires_grad_(False)
        self.model = model
        self.pre = T.Compose([
            T.ToTensor(),
            T.Resize((224, 224), antialias=True),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        from concurrent.futures import ThreadPoolExecutor
        self.pool = ThreadPoolExecutor(max_workers=prep_workers)

    @torch.inference_mode()
    def describe_(self, images: List[np.ndarray]) -> np.ndarray:
        # PIL resize + normalize run in a thread pool (C code, GIL-friendly)
        tensors = list(self.pool.map(self.pre, images))
        x = torch.stack(tensors).to(self.device, non_blocking=True)
        out = self.model(x)
        out = F.normalize(out, dim=1)
        return out.cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def describe_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """Forward in chunks of self.batch_size (bounded VRAM on small GPUs)."""
        chunks = []
        for i in range(0, len(images), self.batch_size):
            chunks.append(self.describe_(images[i: i + self.batch_size]))
        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate(chunks, axis=0)

    def describe_stream(self, stream: Iterator[Tuple[int, np.ndarray]],
                        on_batch=None, progress=None):
        """Consume (key, image) tuples; yield (keys, feats) per batch."""
        buf_im, buf_key = [], []
        for key, im in stream:
            buf_key.append(key)
            buf_im.append(im)
            if len(buf_im) == self.batch_size:
                feats = self.describe_batch(buf_im)
                if on_batch:
                    on_batch(buf_key, feats)
                yield buf_key, feats
                buf_im, buf_key = [], []
        if buf_im:
            feats = self.describe_batch(buf_im)
            if on_batch:
                on_batch(buf_key, feats)
            yield buf_key, feats


class ImageLoader:
    """Prefetching loader (parallel JPEG decode -> bounded queue)."""

    def __init__(self, items: List[Tuple], depth: int = 8, workers: int = 6):
        from concurrent.futures import ThreadPoolExecutor
        self.items = items
        self.q: "queue.Queue" = queue.Queue(maxsize=depth)
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.workers = workers

    def _fill(self):
        n = 0
        for fut in self.pool.map(_load_item, self.items, chunksize=self.workers):
            self.q.put(fut)
            n += 1
        self.q.put(None)

    def __iter__(self):
        t = threading.Thread(target=self._fill, daemon=True)
        t.start()
        while True:
            v = self.q.get()
            if v is None:
                break
            yield v
        t.join()


def _load_item(item):
    return item[0], load_image(item[1])
