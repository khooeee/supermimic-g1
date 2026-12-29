"""Step 3 of the loop: improve the policy inside the world model (Eq. 2 and 3)."""

import torch

from supermimic_g1.config import Config
from supermimic_g1.critic import Critic
from supermimic_g1.optimizers import Optimizers
from supermimic_g1.policy import Policy
from supermimic_g1.tracking_task import TrackingTask
from supermimic_g1.world_model import WorldModel


class PolicyLearner:
    def __init__(
        self,
        policy: Policy,
        critic: Critic,
        world_model: WorldModel,
        task: TrackingTask,
        cfg: Config,
    ):
        self.policy, self.critic, self.world_model = policy, critic, world_model
        self.task, self.cfg = task, cfg
        self.policy_optimizers = Optimizers(policy, cfg.lr, betas=(0.9, 0.95))
        self.critic_optimizers = Optimizers(critic, cfg.lr)
        self.max_value = task.MAX_REWARD / (1 - cfg.gamma)  # the most that can ever be left

    def update(self, start: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.world_model.requires_grad_(False)
        self.critic.requires_grad_(False)
        objective, rewards, rollout = self.imagine(start)
        grad_norm = self.policy_optimizers.step(-objective.mean(), clip_value=0.1)
        return {
            "imagined_reward": rewards.mean() / self.task.MAX_REWARD,
            "grad_norm": grad_norm,
            "critic_loss": self._fit_critic(*rollout),
        }

    def imagine(self, start: dict[str, torch.Tensor]):
        """Play the policy inside the world model, keeping every step differentiable."""
        cfg, task = self.cfg, self.task
        state, last_action, time = start["state"], start["last_action"], start["time"]
        observations, states, actions = [], [], [last_action]
        for _ in range(cfg.horizon):
            observations.append(task.observe(state, actions[-1], time))
            actions.append(self.policy(observations[-1]))
            state = self.world_model(state, actions[-1], start["context"])
            states.append(state)
            time = (time + 1).clamp(max=task.length - 1)
        observations.append(task.observe(state, actions[-1], time))

        # Scoring all steps at once is much quicker than one by one.
        steps = torch.arange(1, cfg.horizon + 1, device=time.device).unsqueeze(1)
        times = (start["time"] + steps).clamp(max=task.length - 1)
        states, actions = torch.stack(states), torch.stack(actions)
        rewards = task.reward(states, actions[1:], actions[:-1], times)
        dones = task.soft_termination(states, times)
        objective, survival = 0.0, 1.0
        for t, (reward, done) in enumerate(zip(rewards.unbind(0), dones.unbind(0))):
            objective = objective + cfg.gamma**t * survival * reward
            survival = survival * (1 - done)
        last = torch.cat([observations[-1], start["context"]], dim=-1)
        value = self.critic(last).clamp(max=self.max_value)
        objective = objective + cfg.gamma**cfg.horizon * survival * value

        seen = torch.stack(observations).detach()
        seen = torch.cat([seen, start["context"].expand(len(seen), -1, -1)], dim=-1)
        rewards = rewards.detach()
        return objective, rewards, (seen, rewards, dones.detach())

    def _fit_critic(self, seen, rewards, dones) -> torch.Tensor:
        cfg = self.cfg
        self.critic.requires_grad_(True)
        with torch.no_grad():
            values = self.critic(seen)
            target, targets = values[-1], []
            for t in reversed(range(cfg.horizon)):
                blend = (1 - cfg.lam) * values[t + 1] + cfg.lam * target
                target = rewards[t] + cfg.gamma * (1 - dones[t]) * blend
                targets.append(target)
            targets = torch.stack(targets[::-1]).clamp(max=self.max_value).flatten()
        inputs, total = seen[:-1].flatten(0, 1), 0.0
        for _ in range(cfg.critic_epochs):
            order = torch.randperm(len(targets), device=targets.device)
            for index in order.chunk(cfg.critic_minibatches):
                loss = (self.critic(inputs[index]) - targets[index]).pow(2).mean()
                self.critic_optimizers.step(loss)
                total = total + loss.detach()
        return total / (cfg.critic_epochs * cfg.critic_minibatches)
