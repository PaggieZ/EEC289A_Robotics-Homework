# EEC289A Robotics Homework — Session Notes

## Objective

Extend the baseline forward-only quadruped locomotion policy into a
command-conditioned policy that tracks multi-direction velocity commands
(forward vx, lateral vy, yaw rate) on a Unitree Go2 robot trained in MuJoCo
via PPO.

---

## Codebase Overview

| Path | Purpose |
|---|---|
| `go2_pg_env/joystick.py` | Core task: obs, action, reward, command sampling |
| `go2_pg_env/base.py` | Go2Env base class, MuJoCo model, PD control, sensor helpers |
| `go2_pg_env/randomize.py` | Domain randomization per environment per episode |
| `configs/course_config.json` | All hyperparameters: reward scales, command ranges, training budget |
| `train.py` | Two-stage PPO training orchestrator |
| `test_policy.py` | Load checkpoint, render demo video |
| `public_eval.py` | Score policy on 4 benchmark episodes |
| `benchmark_specs.py` | Hardcoded benchmark command sequences |
| `notebooks/go2_public_colab_template.ipynb` | Colab training notebook |

### Observation & Action Spaces

| | Size | Contents |
|---|---|---|
| Actor obs | 48 | local_linvel(3), gyro(3), gravity(3), joint_pos_error(12), joint_vel(12), last_action(12), command(3) |
| Critic obs | 123 | All actor obs + clean sensors + privileged state |
| Actions | 12 | Joint position offsets; motor target = default_pose + action × 0.5 |
| Control rate | 50 Hz | 5 MuJoCo substeps per control step |

### Reward Function (14 terms)

- **Task:** `tracking_lin_vel`, `tracking_ang_vel`
- **Stability:** orientation, ang_vel_xy, lin_vel_z, dof_pos_limits, stand_still
- **Efficiency:** torques, action_rate, energy
- **Foot behavior:** feet_slip, feet_clearance, feet_height, feet_air_time, termination

### Two-Stage Training

- **Stage 1 (10M steps):** vx ∈ [0, 0.8], vy = 0, yaw = 0. Forward-only baseline.
- **Stage 2 (20M steps):** Restores stage 1 checkpoint. Multi-direction extension.

---

## Key Functions Explained

### `step()` — joystick.py:271
Core simulation loop called 1000 times per episode (every 0.02s):
1. Apply optional perturbation
2. Step MuJoCo physics (5 substeps)
3. Detect foot contacts, update air time
4. Compute obs, termination, reward
5. Count down command timer, call `sample_command()` when expired
6. Update bookkeeping (last_act, metrics)

### `sample_command()` — joystick.py:573
Called when command timer expires (~every 5 seconds). Returns new `[vx, vy, yaw_rate]`:
- Draws candidate from `[_cmd_min, _cmd_max]`
- Masks each channel by `_cmd_b` (per-channel active probability)
- Blends with current command via 50/50 mask for smooth transitions

### `_command_sampling_profile()` — joystick.py:547
Routes to `_student_stage2_sampling_profile()` during stage 2, otherwise
returns the default `(_cmd_min, _cmd_max, _cmd_b)`.

### `_student_stage2_sampling_profile()` — joystick.py:552
**COMPLETED.** Now returns goal values for multi-direction training:
```python
def _student_stage2_sampling_profile(self, current_command):
    del current_command
    return (
        self._student_stage2_goal_min,   # [-0.6, -0.2, -0.6]
        self._student_stage2_goal_max,   # [ 0.6,  0.2,  0.6]
        self._student_stage2_goal_b,     # [ 1.0, 0.35, 0.35]
    )
```

### Important: reward_scales in course_config.json
`apply_stage_config()` in `course_common.py` only reads **two** reward scales
from the JSON: `action_rate` and `energy`. All other reward scale changes
(tracking_ang_vel, orientation, feet_slip, etc.) must be made directly in
`joystick.py` `default_config()`, NOT in `course_config.json`.

### Public Benchmark — `benchmark_specs.py`
Runs 4 deterministic episodes regardless of training distribution:
| Episode | Segments |
|---|---|
| forward_only | stand → [0.21,0,0] → [0.36,0,0] → stand |
| lateral_only | stand → [0,0.08,0] → [0,0.14,0] → stand |
| yaw_only | stand → [0,0,0.24] → [0,0,0.42] → stand |
| combined | stand → [0.21,0.07,0.15] → [0.36,0.10,0.24] → stand |

Commands are injected directly into `info["command"]`, bypassing `sample_command`.
Values are fractions of safe_command_ranges (vx_max=0.6, vy_max=0.2, yaw_max=0.6).

---

## Changes Made So Far

### joystick.py default_config() — DONE
```python
tracking_lin_vel=2.0,      # was 1.0 — incentivize movement (may need to reduce to 1.5)
tracking_ang_vel=0.8,      # was 0.5 — better yaw tracking
orientation=-8.0,          # was -5.0 — stronger upright penalty
feet_slip=-0.2,            # was -0.1 — penalize sliding more
tracking_sigma=0.25,       # STILL NEEDS CHANGE to 0.1 (sharper reward for backward motion)
```

### joystick.py _student_stage2_sampling_profile — DONE
Returns `self._student_stage2_goal_min/max/b` instead of defaults.

### course_config.json — DONE
```json
"stage_1": { "num_timesteps": 10000000 }
"stage_2": {
    "num_timesteps": 20000000,
    "command_range": { "min": [-0.6,-0.2,-0.6], "max": [0.6,0.2,0.6] },
    "command_keep_prob": [1.0, 0.35, 0.35],
    "student_stage2_goal": {
        "command_range": { "min": [-0.6,-0.2,-0.6], "max": [0.6,0.2,0.6] },
        "command_keep_prob": [1.0, 0.35, 0.35]
    },
    "reward_scales": { "action_rate": -0.03, "energy": -0.002 }
}
```

### demo_rollout — STILL NEEDS UPDATE
Must cover forward, backward, lateral, and turning per assignment requirements.
Also increase `segment_seconds` from 2.5 to 5.0:
```json
"demo_rollout": {
    "segment_seconds": 5.0,
    "segments": [
        [ 0.0,  0.0,  0.0],
        [ 0.4,  0.0,  0.0],
        [ 0.6,  0.0,  0.0],
        [-0.2,  0.0,  0.0],
        [-0.4,  0.0,  0.0],
        [ 0.0,  0.1,  0.0],
        [ 0.0, -0.1,  0.0],
        [ 0.0,  0.0,  0.3],
        [ 0.0,  0.0, -0.3],
        [ 0.4,  0.1,  0.2],
        [ 0.0,  0.0,  0.0]
    ]
}
```

---

## Training Run History

### Run 1 — Baseline (unmodified)
- Stage 1: reward ~29.5, forward-only
- Stage 2: reward ~29.6 (no improvement — _student_stage2_sampling_profile was still no-op)
- **Result:** Robot shakes in place, moves forward briefly, stops for lateral/yaw

### Run 2 — Expanded commands but still unstable
- Stage 2 command range expanded to [-0.6,-0.2,-0.6]/[0.6,0.2,0.6]
- Stage 2: reward dropped to ~20, avg_episode_length=839, robot falling
- **Root cause:** Jump from forward-only to full multi-direction too aggressive

### Run 3 — 20M stage 1, better stage 1 foundation
- Stage 1 (20M): reward 31.87 — much better baseline
- Stage 2: reward 27.75 — still learning, robot mostly stable (avg_episode_length=983)
- **Issue:** Checkpoint selection bug — stale progress.json used old rewards

### Run 4 — Best stable run (pre-tracking_lin_vel change)
- Stage 1 (10M): reward 35.01
- Stage 2 (20M): reward 35.64, avg_episode_length=1000, termination=0.0
- tracking_ang_vel: 756, tracking_lin_vel: 835
- **Issue:** Checkpoint bug again — manually use stage_2/checkpoints/000026214400

### Run 5 — tracking_lin_vel=2.0 applied (current best)
- Stage 1 (10M): reward **50.09** — massive jump from doubled tracking weight
- Stage 2 (20M): reward **52.48**, checkpoint correctly selected (step 26214400) ✓
- **Concerns:**
  - lin_vel_z=-22.52 in stage 1 (bouncing gait, 11x worse than run 4)
  - feet_slip=-18.74 (9x worse than run 4)
  - energy=-124.06 (2x worse)
  - Robot occasionally falls in stage 2 (termination=-0.0078)
- **Status:** Waiting to test backward motion with this checkpoint

---

## Current Status

### What works
- Forward walking ✓
- Stage 2 command expansion working (stage 2 starts at 0 reward, climbs to 52) ✓
- Checkpoint selection fixed (latest run) ✓

### What still needs fixing
1. **Backward motion** — robot still standing still for backward commands
   - Root cause: `tracking_sigma=0.25` too broad, standing still gets 85% reward
   - Fix: `tracking_sigma=0.1` in joystick.py:89
2. **`tracking_lin_vel=2.0` causing instability**
   - Consider reducing to 1.5 if backward motion works
3. **Demo rollout** — missing lateral and yaw segments

---

## Remaining Required Changes

| File | Line | Change | Priority |
|---|---|---|---|
| `joystick.py` | 89 | `tracking_sigma=0.1` | **HIGH** — fixes backward motion |
| `joystick.py` | 69 | `tracking_lin_vel=1.5` | Medium — reduce instability |
| `course_config.json` | 114 | `segment_seconds: 5.0` | Medium — demo visibility |
| `course_config.json` | 115 | Add lateral+yaw segments | **HIGH** — assignment requirement |

---

## Checkpoint Selection Bug

**Problem:** When re-running training into the same `output-dir`, old `progress.json`
files from previous runs cause `export_selected_checkpoint` to pick wrong checkpoints.

**Fix — clear artifacts before each run:**
```python
import shutil
run_dir = COURSE_REPO_DIR / "artifacts" / "run_baseline"
if run_dir.exists():
    shutil.rmtree(run_dir)
```

**Workaround — use latest checkpoint directly:**
```python
CHECKPOINT_DIR = COURSE_REPO_DIR / "artifacts" / "run_baseline" / "stage_2" / "checkpoints" / "000026214400"
```

---

## Tuning Reference

| Symptom | Metric signal | Fix |
|---|---|---|
| Robot stands still for backward | tracking_lin_vel_std high | Reduce tracking_sigma to 0.1 |
| Robot falls during stage 2 | termination < 0, episode_length < 1000 | Reduce command range, increase num_timesteps |
| Bouncy gait | lin_vel_z very negative | Reduce tracking_lin_vel scale |
| Feet sliding | feet_slip very negative | Increase feet_slip penalty magnitude |
| Jerky motion | action_rate very negative | Increase action_rate penalty magnitude |
| Poor yaw tracking | tracking_ang_vel low | Increase tracking_ang_vel scale |
| Robot leans backward but doesn't step | — | tracking_sigma too high (standing still rewarded) |
| Stage 2 starts at reward 0 | — | Normal — expanded commands are working |

## Key Insight: Why stage 2 starts at reward 0

When `_student_stage2_sampling_profile` is correctly returning expanded ranges,
stage 2 evaluation issues lateral/yaw commands the policy has never seen. All
stability costs dominate and total reward clips to 0. Then the policy learns and
reward climbs. This 0 start is CONFIRMATION the expanded commands are working —
if stage 2 started at ~29, it means commands were NOT expanded.

## Important: Only run stage 2 when stage 1 is already good

```
!python train.py --stage stage_2 --output-dir artifacts/run_baseline
```

This reuses the existing stage 1 checkpoint. Only use `--stage both` when
stage 1 needs retraining (i.e. joystick.py reward scales changed).
