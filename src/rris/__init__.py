"""Region-based Reverse Image Search (RRIS) package.

Baseline pipeline per PROJECT_CONTEXT.md:
  Selective Search region proposals -> frozen pretrained ResNet features
  -> LSH/ANN index -> region-crop query protocol (revisited Oxford/Paris)
  with mAP / recall@K evaluation and incremental index updates.
"""
__version__ = "0.1.0"
