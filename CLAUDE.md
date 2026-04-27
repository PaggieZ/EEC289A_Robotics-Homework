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

- **Task:** `tracking_lin_vel` (weight 1.0), `tracking_ang_vel` (weight 0.5)
- **Stability:** orientation, ang_vel_xy, lin_vel_z, dof_pos_limits, stand_still
- **Efficiency:** torques, action_rate, energy
- **Foot behavior:** feet_slip, feet_clearance, feet_height, feet_air_time, termination

### Two-Stage Training

- **Stage 1 (10M steps):** vx ∈ [0, 0.8], vy = 0, yaw = 0. Forward-only baseline.
- **Stage 2 (5M steps):** Restores stage 1 checkpoint. Intended for multi-direction extension.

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
Called when command timer expires. Returns new `[vx, vy, yaw_rate]`:
- Draws candidate from `[_cmd_min, _cmd_max]`
- Masks each channel by `_cmd_b` (per-channel active probability)
- Blends with current command via 50/50 mask for smooth transitions

### `_command_sampling_profile()` — joystick.py:547
Routes to `_student_stage2_sampling_profile()` during stage 2, otherwise
returns the default `(_cmd_min, _cmd_max, _cmd_b)`.

### `_student_stage2_sampling_profile()` — joystick.py:552
**The student homework seam.** Currently a no-op that returns defaults.
Must be modified to return expanded command ranges for multi-direction training.

### `_cmd_min`, `_cmd_max`, `_cmd_b`
Three JAX arrays of shape (3,) for `[vx, vy, yaw_rate]`:
- `_cmd_min/max`: sampling range (how fast the robot can be commanded)
- `_cmd_b`: keep-probability per channel (how often each axis is non-zero)
  - Baseline stage 1: `[1.0, 0.0, 0.0]` → vy and yaw always zero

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

## Current Status

### Observed Problem
Running the public benchmark on the baseline (unmodified) checkpoint produces:
- Robot shakes mildly in place
- Moves forward briefly (forward_only episode segment)
- Stops again when lateral/yaw commands are issued

**Root cause:** Policy was only trained on forward commands. It has no learned
response to vy or yaw_rate inputs — those values never appeared during training.

### What Has NOT Been Done Yet
- `_student_stage2_sampling_profile()` has not been modified (still a no-op)
- `stage_2.command_range` in `course_config.json` still set to forward-only
- Stage 2 has not been retrained with expanded commands

---

## Required Changes

### 1. `go2_pg_env/joystick.py` — line 552

```python
def _student_stage2_sampling_profile(self, current_command):
    del current_command
    return (
        self._student_stage2_goal_min,   # [-0.6, -0.2, -0.6]
        self._student_stage2_goal_max,   # [ 0.6,  0.2,  0.6]
        self._student_stage2_goal_b,     # [ 1.0, 0.35, 0.35]
    )
```

### 2. `configs/course_config.json` — stage_2 block

```json
"stage_2": {
    "num_timesteps": 10000000,
    "command_range": {
        "min": [-0.6, -0.2, -0.6],
        "max": [  0.6,  0.2,  0.6]
    },
    "command_keep_prob": [1.0, 0.35, 0.35],
    "reward_scales": {
        "tracking_ang_vel": 0.8,
        "action_rate": -0.03,
        "energy": -0.002,
        "feet_slip": -0.2
    },
    "restore_previous_stage_checkpoint": true
}
```

### 3. Colab Notebook — cell 2

Update `COURSE_REPO_URL` to point to your own fork so Colab pulls your changes:
```python
COURSE_REPO_URL = "https://github.com/YOUR_USERNAME/EEC289A_Robotics-Homework.git"
```

### 4. Re-run training

```
!python train.py --config configs/colab_runtime_config.json --stage both --output-dir artifacts/run_baseline
```

---

## Tuning Notes

| Symptom | Fix |
|---|---|
| Robot falls during stage 2 | Reduce command range width, increase num_timesteps |
| Robot ignores vy/yaw | Check command_keep_prob is not [1,0,0]; increase tracking_ang_vel scale |
| Jerky motion | Increase action_rate penalty magnitude |
| Feet sliding during lateral motion | Increase feet_slip penalty magnitude |
| Poor yaw tracking | Increase tracking_ang_vel reward scale (default 0.5) |
