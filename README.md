# NeuroX-DRL

> Deep Reinforcement Learning agent for Roblox — trains a character to navigate parkour maps and collect coins using PPO.

```
Roblox Studio  ──HTTP──▶  Python Server (FastAPI + SB3)
     ▲                           │
     └──── actions ◀─────────────┘
```

---

## What is this?

NeuroX-DRL connects a Roblox character to a Python PPO (Proximal Policy Optimization) agent via a local HTTP server. The agent observes the world through raycasts and learns to navigate, jump, and collect coins entirely on its own — no scripted logic, no pathfinding.

---

## Features

- **76-parameter observation space** — wall rays, floor rays at 3 depths, jump arc simulation, ceiling detection, route scores, coin compass, body state
- **Adaptive reward system** — realtime configurable via web dashboard, no restart needed
- **Safe disconnect handling** — pause/resume on Roblox disconnect, watchdog heartbeat
- **Web dashboard** — live reward chart, training trends, model upload, JSON config paste
- **Model migration** — automatically pads weights when obs size changes between versions
- **Curriculum learning friendly** — start simple, gradually increase difficulty

---

## Architecture

```
roblox_client.lua          server.py (FastAPI)
┌──────────────────┐       ┌────────────────────────────┐
│  Raycast sensors │──────▶│ /state  — receives obs      │
│  Reward logic    │       │ /stream — streams actions   │
│  CFG sync        │◀──────│ /api/*  — web panel APIs    │
└──────────────────┘       │                            │
                           │  RobloxEnv (gym.Env)       │
                           │  PPO (stable-baselines3)   │
                           └────────────────────────────┘
```

---

## Observation Space (76 params)

| Group | Count | Description |
|---|---|---|
| Wall rays | 8 | Distance to walls, 8 directions |
| Floor@4 | 8 | Floor depth at 4 studs |
| Floor@8 | 8 | Floor depth at 8 studs |
| Floor@12 | 8 | Floor depth at 12 studs |
| Route scores | 9 | Walk/jump/blocked per direction + toward coin |
| Jump arcs | 8 | Parabolic jump reachability per direction |
| Landing | 1 | Where agent lands if jumping now |
| Ceiling | 8 | Ceiling clearance per direction |
| Velocity memory | 1 | Speed from previous step |
| Coin compass | 10 | Distance, height diff, global/local vectors, angle, dot |
| Body state | 7 | Look vector, velocity, grounded |

---

## Reward System

All rewards are configurable in realtime from the web dashboard without restarting.

| Signal | Default | Description |
|---|---|---|
| Step penalty | -0.001 | Encourages efficiency |
| Coin reward | +15 | Main objective |
| Speed toward coin | dynamic | `vel · coinDir` — jitter-proof |
| Proximity bonus | near only | Only within `max_dist / 3` |
| Facing bonus | small | Looking toward coin |
| Zone exploration | +0.05 | First visit to 25×25 grid cell |
| Still penalty | narrating | Horizontal speed < 1.5 for 20+ steps |
| Spinning penalty | -0.02 | Angular velocity without movement |
| Loop penalty | -0.03 | Revisiting recent positions |
| Death penalty | -3 | Fall or health = 0 |

---

## Setup

### Requirements

```
Python 3.10+
stable-baselines3
fastapi
uvicorn
gymnasium
numpy
torch
```

```bash
pip install stable-baselines3 fastapi uvicorn gymnasium numpy
```

### Run

```bash
python server.py
```

Open `http://localhost:8000` for the web dashboard.

In Roblox Studio, add `roblox_client.lua` as a `Script` in `ServerScriptService`. Make sure **Allow HTTP Requests** is enabled in Game Settings.

---

## Web Dashboard

- **▶ Train** / **▷ Play** / **■ Stop** — control training mode
- **Reward config** — adjust all reward parameters in realtime
- **JSON paste** — paste a config string directly (from Claude or elsewhere)
- **Training params** — learning rate, entropy coef, batch size
- **Model upload** — load a `.zip` model file, old one is auto-backed up
- **Live chart** — reward per episode with trend comparison
- **Log panel** — toggleable VERBOSE mode, level filter, autoscroll
- **Disconnect settings** — pause or stop on Roblox disconnect, configurable timeout

---

## Training Tips

**Start simple.** Place one coin close to spawn. Once `ep_rew_mean` is stable above 10, move it further away. This is curriculum learning and dramatically speeds up training.

**Watch these metrics:**

| Metric | Healthy | Warning |
|---|---|---|
| `ep_rew_mean` | rising | falling for 10k+ steps |
| `value_loss` | < 10 | > 20 (reduce lr or coin_reward) |
| `explained_variance` | > 0.3 | < 0.1 |
| `clip_fraction` | < 0.12 | > 0.2 (reduce lr) |
| `std` | slowly falling | stuck at 1.0 for 50k+ steps |

**Reward hacking signs:**
- Agent sits still but `ep_rew_mean` is positive → proximity or approach bonus is too large
- Agent jumps in place → zone bonus or jump penalty too small
- Agent spins → retreat penalty too small

**If stuck:**
- Reduce all intermediate rewards, increase `coin_reward`
- Make sure delta threshold in Lua is `> 0.2` (prevents jitter-based hacking)
- Start a fresh model rather than trying to fix a corrupted one

---

## Model Migration

When obs size changes, `_load_or_migrate()` automatically:
1. Loads old model without env check
2. Pads new input neurons with small random values (`0.01` scale)
3. Saves migrated model, backs up old one

---

## File Structure

```
NeuroX-DRL/
├── server.py            # FastAPI server, PPO training, web dashboard
├── roblox_client.lua    # Roblox script — sensors, rewards, HTTP
├── roblox_parkour_ai.zip  # trained model (gitignore this)
├── models/              # checkpoints
└── ai_training.log      # full training log
```

---

## License

MIT
