"""
Global random seed utilities for seismoforensics.

Every training run calls :func:`set_global_seed` exactly once at startup
(before any data loading or model construction) so that all stochastic
operations — dataset shuffling, weight initialisation, data augmentation —
are deterministic and reproducible across runs.

Usage::

    from seismoforensics.utils.seed import set_global_seed
    set_global_seed(42)
"""

import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Set all global random seeds for reproducibility.

    Sets seeds for:
    - Python's built-in :mod:`random` module
    - :mod:`numpy`
    - :mod:`torch` (CPU and CUDA, if available)
    - cuDNN determinism flags (if CUDA is available)

    Args:
        seed: Integer seed value. Stored in ``configs/train.yaml``;
              never hardcode this in source files.

    Note:
        ``torch.use_deterministic_algorithms(True)`` is intentionally
        *not* set globally here — some operations lack deterministic
        CUDA kernels and would raise at runtime. Add it explicitly in
        experiments where you need bit-exact reproducibility and can
        accept the performance cost.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # torch is a soft dependency for non-training stages
