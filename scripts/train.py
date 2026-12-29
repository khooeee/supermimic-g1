"""Train one controller.

uv run python scripts/train.py supermimic --rounds 2000
Any knob in config.py can be changed: --set lr=0.002 clip_seconds=30
"""

import argparse
import ast
import json
from pathlib import Path

import torch

from supermimic_g1.config import Config
from supermimic_g1.run_experiment import run_experiment
from supermimic_g1.trainers import TRAINERS

RUNS = Path(__file__).parents[1] / "runs"


def report(path: Path):
    def on_score(trainer, scores: list[dict]) -> None:
        """Print the score and save the controller, so a long run can be watched meanwhile."""
        print(" ".join(f"{name}={value:.4g}" for name, value in scores[-1].items()), flush=True)
        path.with_suffix(".json").write_text(json.dumps(scores))
        torch.save({"policy": trainer.policy.state_dict(), "config": vars(trainer.cfg)}, path)

    return on_score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=TRAINERS)
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--scores", type=int, default=20, help="how often to score it")
    parser.add_argument("--name", help="file name under runs/")
    parser.add_argument("--set", nargs="*", default=[], metavar="KNOB=VALUE")
    args = parser.parse_args()
    knobs = {}
    for item in args.set:
        name, value = item.split("=", 1)
        knobs[name] = value if name in ("clip", "device") else ast.literal_eval(value)
    RUNS.mkdir(exist_ok=True)
    path = RUNS / f"{args.name or args.method}.pt"
    run_experiment(args.method, Config(**knobs), args.rounds, args.scores, report(path))
