# Runbook — train, watch, export

Commands verified end to end on a **DGX Spark (GB10, linux-aarch64)**, 2026-08-29.
Task-level design guidance lives in [AGENTS.md](../AGENTS.md); this file is just
the operational sequence, with the flags that are easy to forget.

## 0. One-time setup

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"      # add to ~/.bashrc — uv installs here
export UV_HTTP_TIMEOUT=600                # first sync pulls ~2 GB of CUDA wheels;
                                          # uv's 30 s default aborts mid-download on ARM
uv sync
```

**Verify the aarch64 torch routing before spending GPU hours.** On linux-aarch64
PyPI's torch wheel is CPU-only, which makes mjlab's `select_gpus()` die with
`IndexError` before iteration 0. `[tool.uv.sources]` routes torch to the cu129
index on this platform only:

```bash
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
# want: 2.9.1+cu129 12.9 1
# bad:  2.9.1+cpu   None 0   <- routing broke; see the torch notes in pyproject.toml
```

`tests/test_aarch64_cuda_torch.py` locks this in. Run the suite too — CPU-only,
~9 s, no GPU needed:

```bash
uv run --with pytest pytest tests/          # 155 passed
uv run list-envs                            # live task registry
```

### Known-benign warning on GB10

GB10 is compute capability **sm_121**; torch 2.9.1+cu129 ships kernels up to
sm_120, so every run prints:

```
Found GPU0 NVIDIA GB10 which is of cuda capability 12.1.
Minimum and Maximum cuda capability supported by this version of PyTorch is (8.0) - (12.0)
```

It runs fine — PTX JIT forward-compiles within the 12.x family. Verified with a
real matmul and a full training step. Not an error, but it does mean kernels are
JIT'd rather than precompiled for this arch.

## 1. Smoke test — always, before any long run

Five iterations at 64 envs catches ~95% of config errors for cents.

```bash
uv run train <TASK_ID> --env.scene.num-envs 64 --agent.max_iterations 5 \
    --agent.logger tensorboard
```

Check in the output:

- actor obs group is **`(61,)`**, action shape **14** (critic is 76)
- `Episode_Termination/nan_state: 0.0`
- every reward term present, and **every `Episode_Reward/<penalty>` ≤ 0**
  (the infallible sign-convention check — see AGENTS.md)
- curricula at their stage-0 values

## 2. Train

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck \
    --env.scene.num-envs 4096 \
    --agent.max_iterations 6000 \
    --agent.logger tensorboard          # omit once `wandb login` is done
```

**`--agent.max_iterations` is not optional in practice.** The config default is
`50_000`, which never terminates on its own. Budgets from AGENTS.md: simple
episodic tricks ≈ 1000 iterations, gaits and curriculum-heavy recovery
4000–6000.

**`--agent.logger tensorboard`** only because this box has no wandb credentials
(`RslRlOnPolicyRunnerCfg.logger` defaults to `"wandb"`, which blocks on an
interactive login). Once you `wandb login`, drop the flag — AGENTS.md's whole
run-reading workflow, and `play`/`export`'s `--wandb-run-path`, assume wandb.

Outputs land in `logs/rsl_rl/<experiment_name>/<timestamp>_<run_name>/`:
checkpoints every 250 iterations (`save_interval`), a tfevents file, the
auto-exported ONNX, and a `git/` diff snapshot of the working tree.

### Measured throughput (GB10, 4096 envs, Velocity-Flat)

| | |
|---|---|
| Steps/second | ~38 000 |
| Iteration time | ~2.6 s |
| 6000 iterations | ~4 h 20 m |
| Usable gait | ~1 500–2 500 iterations (~1–2 h) |

### Resume

The logger is fixed at runner construction — you cannot attach wandb to a run
already in flight. But resuming from a local checkpoint is cheap and needs no
wandb, so switching loggers mid-run costs only the iterations since the last
250-checkpoint:

```bash
uv run train Mjlab-Velocity-Flat-MicroDuck --env.scene.num-envs 4096 \
    --agent.max_iterations 6000 --agent.resume True \
    --agent.load-run 2026-08-29_07-49-07_velocity \
    --agent.load-checkpoint model_2500.pt
```

## 3. Watch a policy — browser viewer

mjlab's **viser** viewer serves a 3D scene over HTTP. No X11, works over SSH,
and runs alongside a live training run (GB10's unified memory means no OOM; you
just share SMs, so both slow a little).

```bash
uv run play Mjlab-Velocity-Flat-MicroDuck \
    --checkpoint-file logs/rsl_rl/velocity/<run>/model_2500.pt \
    --viewer viser --num-envs 4
```

Prints:

```
╭────── viser (listening *:8080) ───────╮
│   HTTP      │ http://localhost:8080   │
│   Websocket │ ws://localhost:8080     │
╰───────────────────────────────────────╯
```

Binds `0.0.0.0:8080`, so it's reachable as `http://<host>:8080` from the LAN.
From a laptop over SSH:

```bash
ssh -L 8080:localhost:8080 <user>@<host>    # then open http://localhost:8080
```

Other viewers: `--viewer native` (local MuJoCo window, needs a display),
`--viewer auto` (default). Loading by wandb run instead of a local file:
`--wandb-run-path <entity/project/run_id>`.

**Note on play mode:** `play=True` shortens the push interval to 0.5–1.0 s
(vs 3–6 s in training), so the robot gets shoved constantly. That's deliberate
robustness display, not instability.

What to actually look for — the metrics cannot tell you these (AGENTS.md):
head droop while walking, whether turning is a real pivot or a shuffle, foot
scuffing, and *which geom touches* on a fall.

## 4. Export to ONNX

**Mandatory path.** `scripts/export.py` bakes the observation normalizer into
the graph; in-sim play hides the bug because it applies the normalizer anyway,
so never hand-convert a checkpoint.

```bash
uv run scripts/export.py Mjlab-Velocity-Flat-MicroDuck \
    --checkpoint-file logs/rsl_rl/velocity/<run>/model_2500.pt \
    --onnx-file walk.onnx --num-envs 8
# or: --wandb-run-path <entity/project/run_id>
```

Verify before shipping to a robot:

```bash
uv run --with onnx python -c "
import onnx, numpy as np, onnxruntime as ort
m = onnx.load('walk.onnx')
sh = lambda t: [d.dim_value or d.dim_param for d in t.type.tensor_type.shape.dim]
print('in', sh(m.graph.input[0]), '-> out', sh(m.graph.output[0]))   # [1,61] -> [1,14]
print('normalizer baked:', {n.op_type for n in m.graph.node} >= {'Sub','Div'})
s = ort.InferenceSession('walk.onnx')
o = s.run(None, {s.get_inputs()[0].name: np.zeros((1,61), np.float32)})[0]
print('inference OK', o.shape, np.isfinite(o).all())
"
```

Then rehearse deployment on CPU before touching hardware:

```bash
uv run scripts/infer_policy.py --walking walk.onnx --new-cmd-obs
```

## 5. Local metrics without wandb

Tensorboard data is written regardless of the `--agent.logger` choice:

```bash
uv run --with tensorboard tensorboard --logdir logs/rsl_rl/velocity
```

Quick terminal scrape of the training log — iteration, reward, gait health:

```bash
sed 's/\x1b\[[0-9;]*m//g' train.log | awk '
/Learning iteration/ {it=$3} /Mean reward:/ {r=$3}
/Mean episode length:/ {el=$4} /Episode_Reward\/air_time:/ {air=$2}
/peak_height_mean:/ {ph=$2} /error_vel_yaw:/ {y=$2}
/nan_state:/ {printf "%-11s rew=%-8s eplen=%-8s air=%-7s peakH=%-8s yawErr=%s\n", it,r,el,air,ph,y}
' | awk 'NR%50==0'
```

### Reading a run

Per AGENTS.md, plus what the 2026-08-29 velocity run actually showed:

- **Mean reward rising is not enough** — it can climb on regularizers alone.
  Watch the MAIN task term (`track_linear_velocity`) and `air_time` grow.
- **Every `Episode_Reward/<penalty>` must stay ≤ 0.** Non-negotiable.
- **`Episode_Reward/*` is the WEIGHTED value**, so a term at weight 0 reads 0
  regardless of behavior. Interpret against the curriculum schedule.
- **Expect a dip at each curriculum boundary**, recovering within ~100–300
  iterations. A dip that *stays* down means the pacing is wrong.
- **`air_time` is not comparable across a `standing_envs` change** — it is gated
  on `command_threshold`, so standing envs contribute zero by construction.
  Raising `standing_envs` 20% → 25% cuts the mean ~6% with no behavior change.
  Use `peak_height_mean` (~14–15 mm is healthy) and `fell_over` as the honest
  gait metrics.
- **Turning trains late.** `track_angular_velocity` sat at 0.14 while forward
  walking consolidated, then climbed to 0.70 by iteration 2500. Don't touch
  reward weights over an apparently-stalled yaw term before ~1500.
- **Sample densely before calling a trend.** Reward oscillates ±5 per
  iteration; three sparse snapshots can trace a slope that isn't there.
- **Entropy collapse alone is not failure.** This run fell to std 0.18 by
  iteration 1800 while `air_time` and peak foot height held steady. The
  documented failure mode (run `5yay13u4`) had entropy collapse *plus* the gait
  dying — `air_time` 1.01 → 0.02, peak height 15 mm → 2 mm. Check the gait
  metrics, not the entropy.
