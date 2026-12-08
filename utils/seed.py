"""Global seeding helpers shared by every entry point, maintained by member 1.

Every experiment in this project is reproducible from ``configs/default.json``
plus a seed, so the seeding logic lives in one place instead of being copied
into each training script. NumPy and PyTorch are imported inside the functions,
so ``--help`` keeps working before the scientific stack is installed.
"""

from __future__ import annotations

import os
import random
from typing import Any


def set_global_seed(seed: int, deterministic: bool = False) -> int:
    """Seed ``random``, ``numpy`` and ``torch`` and return the seed used.

    Args:
        seed: Experiment seed; ``42`` for every run reported in the course.
        deterministic: When True, also force cuDNN into deterministic mode.
            Slower, but reproducible on GPU; irrelevant on a CPU-only setup.

    Returns:
        The seed that was applied, so callers can log it directly.
    """
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Hash randomisation would otherwise leak into set/dict iteration order.
    os.environ["PYTHONHASHSEED"] = str(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    return seed


def make_generator(seed: int, device: str | Any = "cpu") -> Any:
    """Build a ``torch.Generator`` for the mask / rotation helpers.

    Keeps the randomness used inside a method independent of the global RNG, so
    a data loader iteration order change cannot shift the augmentation stream.
    """
    import torch

    return torch.Generator(device=device).manual_seed(seed)


def seed_worker(worker_id: int) -> None:
    """``DataLoader`` ``worker_init_fn``: give each worker a distinct, stable seed."""
    import numpy as np
    import torch

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def read_seed(config: dict[str, Any], override: int | None = None) -> int:
    """Resolve the run seed: an explicit CLI override wins, else the first config seed."""
    if override is not None:
        return int(override)
    return int(config["seeds"][0])
