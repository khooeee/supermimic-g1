"""SuperMimic against PPO with equal training time: uv run python scripts/compare.py

First times a round of each method; leave the computer alone for those few minutes. Then gives
each method the number of rounds that fit in the time budget. Finished runs are kept, so an
interrupted comparison picks up where it stopped.
"""

import argparse
import json
from pathlib import Path

import torch

from supermimic_g1.config import Config
from supermimic_g1.run_experiment import run_experiment
from supermimic_g1.time_methods import time_methods

ROOT = Path(__file__).parents[1]
RECORDS = ROOT / "results" / "methods.json"


def summary(run: dict) -> str:
    last = run["scores"][-1]
    return (
        f"{run['method']:10s} seed {run['seed']}  score {last['score']:.3f}  "
        f"falls {last['fall_rate']:.1%}  off by {last['miss_cm']:.1f} cm  "
        f"{last['sim_steps'] / 1e6:.0f}M simulator steps"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=float, default=30, help="training time per run")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--scores", type=int, default=30, help="how often to score each run")
    parser.add_argument("--at-most", type=int, default=99, help="stop after this many new runs")
    args = parser.parse_args()
    for folder in ("results", "runs"):
        (ROOT / folder).mkdir(exist_ok=True)
    if RECORDS.exists():
        records = json.loads(RECORDS.read_text())
    else:
        seconds = time_methods(Config(), warm_up=240, seconds=240)
        records = {"minutes": args.minutes, "seconds_per_round": seconds, "runs": []}
        RECORDS.write_text(json.dumps(records, indent=1) + "\n")
    if records["minutes"] != args.minutes:
        raise SystemExit(f"{RECORDS} holds runs of {records['minutes']} minutes; move it first")
    print(records["seconds_per_round"], flush=True)
    finished = {(run["method"], run["seed"]) for run in records["runs"]}
    stop_at = len(finished) + args.at_most
    for seed in range(args.seeds):
        for method, seconds in records["seconds_per_round"].items():
            if (method, seed) in finished or len(records["runs"]) >= stop_at:
                continue
            cfg, rounds = Config(seed=seed), round(args.minutes * 60 / seconds)
            trainer, scores = run_experiment(method, cfg, rounds, args.scores)
            for score in scores:
                score["seconds"] = score["round"] * seconds
            records["runs"].append({"method": method, "seed": seed, "scores": scores})
            RECORDS.write_text(json.dumps(records, indent=1) + "\n")
            saved = {"policy": trainer.policy.state_dict(), "config": vars(cfg)}
            torch.save(saved, ROOT / "runs" / f"{method}-{seed}.pt")
            print(summary(records["runs"][-1]), flush=True)
