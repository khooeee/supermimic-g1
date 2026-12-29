"""Score a policy in the real simulator: 10-second walks from fixed points in the recording."""

import torch

from supermimic_g1.g1_sim import G1Sim
from supermimic_g1.motion import Motion
from supermimic_g1.tracking_task import TrackingTask

EVAL_SEED = 12345


@torch.no_grad()
def evaluate(policy, motion: Motion, task: TrackingTask, robots: int = 256) -> dict[str, float]:
    """`score` is the share of the best possible reward; falling early scores low."""
    sim, device = G1Sim(motion, robots, seed=EVAL_SEED), task.target.device
    last_start = max(1, motion.length - 1 - sim.EPISODE_STEPS)
    everyone = torch.ones(robots, dtype=torch.bool)
    sim.reset(everyone, torch.linspace(0, last_start, robots).long())
    steps = min(sim.EPISODE_STEPS, motion.length - 2)
    alive, falls, total, miss, walked = everyone.to(device), 0, 0.0, 0.0, 0
    for _ in range(steps):
        now = {name: value.to(device) for name, value in sim.observe().items()}
        action = policy(task.observe(now["state"], now["last_action"], now["time"]))
        result = {name: value.to(device) for name, value in sim.step(action).items()}
        state, time = result["final_state"], result["final_time"]
        reward = task.reward(state, result["action"], now["last_action"], time)
        parts = task.kinematics(state)[0] - task.target_bodies[0][time]
        total = total + (alive * reward).sum()
        miss = miss + (alive * parts.norm(dim=-1).mean(-1)).sum()
        walked = walked + alive.sum()
        falls = falls + (alive & result["terminated"]).sum()
        alive = alive & ~(result["terminated"] | result["truncated"])
    return {
        "score": (total / (robots * steps * task.MAX_REWARD)).item(),
        "fall_rate": (falls / robots).item(),
        "miss_cm": 100 * (miss / walked).item(),
    }
