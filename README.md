# SuperMimic G1

[SuperMimic](https://arxiv.org/abs/2610.28480) trains a humanoid robot's controller inside a learned copy of the simulator. This repo tries the method on the paper's own robot, the Unitree G1 with 29 motors, copying one recorded walk instead of the paper's 40 recordings, and then two dances. It compares the method with PPO, the usual trial-and-error method. It follows [supermimic-walker](https://github.com/khooeee/supermimic-walker) and [supermimic-cartpole](https://github.com/khooeee/supermimic-cartpole), which explains the idea.

It trains on a laptop, in the simulator only. Nothing here was tried on a real robot.

## The task

Copy a person's walk without falling. The recording is 4.4 minutes long: mostly a slow walk, with a faster stretch and turns in the middle. The controller sees where the recording will be over the next second and sets the 29 motors 50 times a second. Every robot has a different floor grip and balance, and the controller isn't told which.

The score is the paper's: how closely the robot's body follows the recording. A robot has fallen when its hips are more than 25 cm too high or low, or tilted too far.

## Results

Score is the share of the best possible reward over 10 seconds in MuJoCo, on 256 robots not used in training, starting at different moments of the recording. Each method got 60 minutes of training per run, on an Apple M5.

| | SuperMimic | PPO |
|---|---|---|
| Score (each of 3 runs) | 0.974, 0.973, 0.974 | 0.712, 0.727, 0.715 |
| Falls within 10 seconds | none | 13%, 16%, 14% |
| Body parts off by, on average | 3.4, 3.5, 3.4 cm | 31.5, 25.1, 26.9 cm |
| Time to reach 0.70 | 4 minutes | 48–60 minutes |
| Time to reach 0.90 | 8–10 minutes | not reached |
| Simulator steps used | 17 million | 77 million |
| Walked the whole 4.4 minutes | 64, 64, 64 of 64 robots | 0, 0, 1 of 64 robots |

![Score against training time and simulator steps](results/methods.png)

**SuperMimic learns this far faster.** It passes PPO's one-hour score within 4 minutes. On the simpler walker the two methods were nearly level. A likely reason is that this robot has more motors and is slower to simulate, which favours a method that needs fewer simulator steps.

**Only SuperMimic finishes the recording.** All 192 of its robots walked from start to end, about 2 cm from the recorded path. Most of PPO's got through more than three and a half minutes, then fell around 3:45, where the person steps sideways and then turns sharply.

**PPO was still improving when its hour ended.** This shows which method gets further in an hour on this laptop, not how good PPO can get. PPO is normally run with thousands of robots on a large graphics card, where simulator steps are cheap.

**Part of the lead may come from the optimizer.** SuperMimic uses Muon for its hidden layers, as the official code does, while PPO uses Adam, as is usual. On the walker, that explained most of the difference in score. It wasn't tested here.

**What was tuned.** Each method got one trial with its first settings and then three more, with about 10 minutes' worth of training each:

| SuperMimic trial | Score | PPO trial | Score |
|---|---|---|---|
| First settings (learning rate 1e-3) | 0.89 | First settings | 0.05 |
| **Learning rate 2e-3** | **0.93** | **Each round may move the policy twice as far** | **0.12** |
| Learning rate 5e-4 | 0.83 | Half the exploration at first | 0.09 |
| Larger world model | 0.91, stopped at three quarters | Both changes | 0.11 |

The larger world model was level with the smaller one at the same point, and each of its rounds takes more work. The settings in bold were used for the comparison. PPO couldn't walk yet when its trials ended, so they may not have found its best settings for a full hour.

## Harder recordings: two dances

The same settings, trained from scratch on two dances:

- **Upright dance (`dance1_subject2`, 2.2 minutes):** the dancer stays on their feet, but the joints move about three times as fast as in the walk, with a few small jumps.
- **Floor dance (`dance2_subject4`, 3.8 minutes):** mostly on the feet, except at 0:58 the dancer drops to the floor, rolls nearly upside down, and gets back up by 1:02.

| | Upright dance (1 run) | Floor dance (1 run) | Walk (3 runs) |
|---|---|---|---|
| Score | 0.903 | 0.888 | 0.974, 0.973, 0.974 |
| Falls within 10 seconds | none | 0.4% | none |
| Body parts off by, on average | 4.5 cm | 5.0 cm | 3.4, 3.5, 3.4 cm |
| Finished the whole recording | 64 of 64 robots | 58 of 64 robots | 64, 64, 64 of 64 robots |

Both got the same number of training rounds as the walk (8,353), and neither score was still rising much by the end. On the floor dance, 63 of 64 robots got past the floor roll (1 fell right after at 1:03, and 5 fell at 2:45); started just before the move (0:52 to 1:06), all 64 went down to the floor and got back up. Each is a single run of SuperMimic. PPO wasn't trained on either dance, so this says nothing about how the two compare there.

## Run it

```bash
uv run python scripts/train.py supermimic --rounds 1500 --name mine   # about 11 minutes
uv run python scripts/watch.py --controller runs/mine.pt     # watch it live in a browser, push it
uv run python scripts/whole_walk.py runs/mine.pt             # can it finish the whole recording?
uv run python scripts/compare.py --minutes 60                # all 6 runs, about 6 hours
uv run python scripts/plot.py                                # redraw the chart

# either dance, for as many rounds as each run of the comparison
uv run python scripts/train.py supermimic --rounds 8353 --name dance --set clip=dance1_subject2
uv run python scripts/train.py supermimic --rounds 8353 --name floor-dance --set clip=dance2_subject4
```

The first run with a recording downloads it, and `watch.py` downloads the robot's shell. Needs a Mac with Apple silicon. Change `device` in `src/supermimic_g1/config.py` to run elsewhere.

## What differs from the paper

- **One recording at a time instead of 40 together.** Each controller is tested on the same recording it trained on, so this doesn't show whether it could copy a new one.
- **Smaller everything:** 512 simulators instead of 4,096, networks up to 512 wide instead of 2,048, and about 8,400 updates instead of 320,000. `config.py` lists the paper's value next to each one.
- **Higher learning rate:** 2e-3 instead of 2e-4.
- **The controller sees the robot's true state,** including its position and speed, which a real robot has to estimate.
- **Left out:** observation history, and practising hard moments more often.

## Licenses

The code is [MIT](LICENSE). The robot model in `src/supermimic_g1/g1/` comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) under its own [BSD-3 license](src/supermimic_g1/g1/LICENSE).

The recordings aren't included. They are `walk1_subject1`, `dance1_subject2` and `dance2_subject4` from the [LAFAN1 dataset](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), [converted to this robot by Unitree](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset). LAFAN1 is CC BY-NC-ND 4.0: no commercial use, and no sharing of changed versions. That is why there are no trained controllers or animations here either.
