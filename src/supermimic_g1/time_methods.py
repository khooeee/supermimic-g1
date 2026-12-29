"""How long one training round takes with each method, on a computer that is already warm."""

import time
from collections.abc import Callable

import torch

from supermimic_g1.config import Config
from supermimic_g1.trainers import TRAINERS

BLOCK = 20  # seconds


def time_methods(cfg: Config, warm_up: float, seconds: float) -> dict[str, float]:
    """Takes turns, so both methods meet the same conditions. Returns seconds per round."""
    torch.set_num_threads(1)
    trainers = {name: make(cfg) for name, make in TRAINERS.items()}
    began, spent, rounds = (
        time.perf_counter(),
        dict.fromkeys(TRAINERS, 0.0),
        dict.fromkeys(TRAINERS, 0),
    )
    while time.perf_counter() - began < warm_up + seconds:
        warm = time.perf_counter() - began >= warm_up
        for name, trainer in trainers.items():
            taken, count = _block(lambda trainer=trainer: trainer.iterate(0.0))
            if warm:
                spent[name] += taken
                rounds[name] += count
    return {name: spent[name] / rounds[name] for name in TRAINERS}


def _block(work: Callable[[], object]) -> tuple[float, int]:
    began, count = time.perf_counter(), 0
    while time.perf_counter() - began < BLOCK:
        work()
        torch.mps.synchronize()
        count += 1
    return time.perf_counter() - began, count
