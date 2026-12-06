"""Reproducibility: seed every RNG source used in the pipeline."""
import os
import random

import numpy as np

DEFAULT_SEED = 13


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:  # torch not installed (docs-only builds)
        pass
