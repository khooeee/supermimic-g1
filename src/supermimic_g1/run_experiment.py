"""Train one controller and record its score in the real simulator along the way."""

import torch

from supermimic_g1.config import Config
from supermimic_g1.evaluate import evaluate
from supermimic_g1.trainers import TRAINERS


def run_experiment(method: str, cfg: Config, rounds: int, evaluations: int, on_score=None):
    """Returns (trainer, scores). `on_score(trainer, scores)` is called after each scoring."""
    torch.set_num_threads(1)
    trainer, scores, stats = TRAINERS[method](cfg), [], {}
    for i in range(rounds + 1):
        if i >= len(scores) * rounds / evaluations:
            score = {"round": i, "sim_steps": trainer.sim_steps}
            score |= {name: value.item() for name, value in stats.items()}
            scores.append(score | evaluate(trainer.policy, trainer.motion, trainer.task))
            if on_score:
                on_score(trainer, scores)
        if i < rounds:
            stats = trainer.iterate(i / rounds)
    return trainer, scores
