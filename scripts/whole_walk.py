"""Can it finish the whole recording? uv run python scripts/whole_walk.py runs/supermimic-0.pt

Starts 64 robots, each built a little differently, at the first moment and lets them walk to the
end. A robot that falls is out.
"""

import argparse

import torch

from supermimic_g1.config import Config
from supermimic_g1.g1_sim import G1Sim
from supermimic_g1.motion import Motion
from supermimic_g1.policy import Policy
from supermimic_g1.robot import DT, POSITION

ROBOTS = 64

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("controller")
    saved = torch.load(parser.parse_args().controller, map_location="cpu")
    cfg = Config(**saved["config"])
    policy = Policy(cfg.policy_hidden)
    policy.load_state_dict(saved["policy"])
    motion = Motion.load(cfg.clip, cfg.clip_start, cfg.clip_seconds)
    sim = G1Sim(motion, ROBOTS, seed=99)
    sim.EPISODE_STEPS = motion.length
    walking = torch.ones(ROBOTS, dtype=torch.bool)
    sim.reset(walking, torch.zeros(ROBOTS, dtype=torch.long))
    drift, falls = [], []
    with torch.no_grad():
        for step in range(motion.length - 1):
            now = sim.observe()
            seen = sim.task.observe(now["state"], now["last_action"], now["time"])
            result = sim.step(policy(seen))
            fell = walking & result["terminated"]
            falls += [step * DT] * int(fell.sum())
            walking = walking & ~result["terminated"]
            if not walking.any():
                break
            away = result["final_state"][:, POSITION] - sim.task.target[step + 1, POSITION]
            drift.append(away[walking, :2].norm(dim=-1).mean().item())
    print(f"{int(walking.sum())} of {ROBOTS} walked all {motion.length * DT:.0f} seconds")
    print(f"on average {100 * sum(drift) / len(drift):.0f} cm from the recorded path")
    if falls:
        print("falls at", ", ".join(f"{second:.0f} s" for second in falls))
