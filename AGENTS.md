# SuperMimic G1

The training method from the SuperMimic paper (arXiv 2610.28480) on the paper's own robot, the Unitree G1, copying one recorded walk on a laptop, compared with PPO. The step after [supermimic-walker](https://github.com/khooeee/supermimic-walker). Results are in [README.md](README.md).

Check changes with `uv run ruff check . && uv run pytest -q`.

## Code map (`src/supermimic_g1/`)

- **Robot:** `robot.py` (motors, standing pose, how a state is written down), `robot_model.py` and `g1/` (the MuJoCo model, from MuJoCo Menagerie).
- **Recording:** `motion.py` (loads a clip), `download.py` (fetches clips and the robot's shell into `downloads/`, which git ignores).
- **Task:** `tracking_task.py` (goal, reward, falling), `kinematics.py` (where each body part is), `rotations.py`, `mujoco_state.py`.
- **Simulator:** `g1_sim.py` (many robots in MuJoCo).
- **The method:** `supermimic_trainer.py` (the loop), `world_model.py` and `world_model_learner.py` (Eq. 1), `policy.py`, `critic.py` and `policy_learner.py` (Eq. 2 and 3), `replay_buffer.py`, `optimizers.py` (Muon and Adam), `networks.py`.
- **Comparison:** `ppo_trainer.py`, `evaluate.py`, `run_experiment.py`. Every knob is in `config.py`.
- **Watching:** `robot_view.py` (draws one robot and the recording), `live_show.py`, `scripts/watch.py` and `demo/live.html`.
- **`scripts/`:** `train.py`, `compare.py`, `plot.py`, `watch.py`, `whole_walk.py` (can a controller finish the recording?). Charts and numbers go to `results/`; saved controllers go to `runs/`, which git ignores.

## Rules

- Never commit a clip or anything made from one, such as a controller or an animation of the recording. The original recordings (LAFAN1) are CC BY-NC-ND: changed versions may not be shared.
- MuJoCo runs on the processor and gives no gradients. The learner may only see what goes in and out.
- Both methods share the networks, simulator, reward and scoring. Tune them equally, and say in the README what was tried.
- Compare methods at equal training time, timed with nothing else running.
- When code that affects training changes, rerun `compare.py` and `plot.py` and update the README numbers together. Report every seed.
