# CARLA Racing – Single-Agent PPO Baseline

Step 1 of the thesis *Multi-Agent Reinforcement Learning Framework for Competitive Autonomous Racing in CARLA Simulator*.

## Files
| File | Purpose |
|---|---|
| `track.py` | Builds the race track from CARLA waypoints; progress, lateral offset, lookahead. Reused later for multi-agent. |
| `carla_racing_env.py` | Gymnasium environment: one car, observations, actions, reward, termination. |
| `train_ppo.py` | Trains PPO (Stable-Baselines3) with checkpoints and TensorBoard logs. |
| `evaluate.py` | Watches a trained model drive and prints distance, laps, speed. |

## Setup (Windows, done once)
Python environment `C:\venvs\carla` (Python 3.12) with:
```powershell
pip install carla==0.9.16 gymnasium stable-baselines3 tensorboard pettingzoo
```

## Run
**PowerShell window 1 – simulator** (no activation needed):
```powershell
cd C:\Users\hsoym\Desktop\Carla\CARLA_0.9.16
.\CarlaUE4.exe -quality-level=Low -ResX=800 -ResY=600 -windowed
```
**Window 2 – project** (VS Code terminal or PowerShell):
```powershell
C:\venvs\carla\Scripts\Activate.ps1
cd "C:\Users\hsoym\Desktop\Carla\Thesis code"
python train_ppo.py --check                 # 1. sanity check the env
python train_ppo.py --timesteps 20000       # 2. short smoke test (~minutes)
python train_ppo.py --timesteps 1000000     # 3. real training (hours)
tensorboard --logdir runs                   # progress at http://localhost:6006
```
Watch the trained car drive:
```powershell
python evaluate.py runs\ppo_single\final_model.zip --episodes 5
```
Continue training from a checkpoint:
```powershell
python train_ppo.py --resume runs\ppo_single\checkpoints\ppo_racing_500000_steps.zip
```
Tip: keep the charger plugged in and GiMATE on Performance mode during training.
Minimise the CARLA window while training – the env already disables 3D rendering.

## Track
On start the env prints the track length and whether it is a closed loop.
If it is **not** closed, try other start points: `--spawn-index 1`, `2`, … until you get a
closed loop on the Town04 highway (≈ several km). Write down the index you use – it belongs in the thesis.

## What to watch in TensorBoard
- `rollout/ep_rew_mean` – should rise steadily.
- Monitor CSV in `runs/ppo_single/` – `distance`, `laps`, `reason` per episode
  (early on mostly `off_track`/`collision`, later `time_limit` = the car survives the whole episode).

## Tuning knobs (document every change for the thesis)
- Reward weights in `CarlaRacingEnv.step()` (progress, lateral, steering smoothness, penalties).
- `max_lateral` (how far off the centre line counts as off-track).
- `LOOKAHEAD_OFFSETS` (how far ahead the agent "sees").
- PPO hyper-parameters in `train_ppo.py`.

## Next step: multi-agent
Spawn 2 cars on the same `RaceTrack`, add opponent position/speed (relative, in the car's frame)
to each observation, add overtaking reward, and wrap it as a PettingZoo `ParallelEnv`.

## Obstacles (two-car racing)
Cones, barriers and boxes can be placed on the track (`obstacles.py`). They sit up to 3 m to the
side of the centre line (always room to pass), at least 40 m apart, and move to a new random
layout every `--shuffle-every` finished episodes so the cars learn to avoid obstacles in general.
Traffic lights are set to green and frozen, so nothing stops the cars.

With obstacle sensing each car also sees the 3 nearest obstacles within 60 m ahead
(observation grows from 30 to 39 values). Hitting an obstacle: -30 and the episode ends;
passing one cleanly: +1.

Training is done in two stages (curriculum):
```powershell
# stage 1: learn the track, obstacle sensing on but no obstacles yet
python train_marl.py --run-name marl_obs_stage1 --obstacle-obs --timesteps 1000000
# stage 2: continue from stage 1 with 6 obstacles
python train_marl.py --run-name marl_obs_stage2 --obstacles 6 --resume runs\marl_obs_stage1\final_model.zip --timesteps 1000000
# watch
python evaluate_marl.py runs\marl_obs_stage2\final_model.zip --obstacles 6 --camera bird --seconds 180 --realtime
```
Old models (30 values, e.g. `runs\marl_2cars`) still run without obstacles, but cannot be
resumed with obstacles. `train_marl.py` refuses to overwrite a run folder that already holds a
`final_model.zip`; give every run its own `--run-name`.

## Own circuit: RaceTrack level (TrackGenerator + circuit_centerline.csv)
The cars are RL agents on the custom circuit built in the editor. The map has no OpenDRIVE roads,
so the track comes from the same centreline CSV the TrackGenerator uses (`--track-csv`).
Everything else (self-play PPO, opponent observation, overtaking reward, obstacles) is unchanged,
so the observation is still 30 (or 39 with obstacle sensing) values.

1. Editor: open `RaceTrack`, press **Play** (this starts the CARLA server on port 2000).
   Do **not** run `spawn_cars.py` at the same time (those are scripted cars, not agents).
2. Train:
```powershell
python train_marl.py --track-csv tracks\circuit_centerline.csv --cars 2 --run-name race_2cars --timesteps 1000000
# more cars, starting from the 2-car policy (same network, more opponents)
python train_marl.py --track-csv tracks\circuit_centerline.csv --cars 4 --run-name race_4cars --resume runs\race_2cars\final_model.zip
# transfer: start from the Town04 policy instead of from scratch
python train_marl.py --track-csv tracks\circuit_centerline.csv --run-name race_from_town04 --resume runs\marl_2cars\final_model.zip
```
3. Watch:
```powershell
python evaluate_marl.py runs\race_2cars\final_model.zip --track-csv tracks\circuit_centerline.csv --cars 2 --camera bird --realtime
```
Off-track limit is 7 m from the centre line (6 m asphalt + 1 m kerb); change with `--max-lateral`.
If TrackGenerator1 is not at 0,0,0, pass its location in metres with `--origin X Y Z`.
Contacts that push the car mostly upwards (driving over the road blocks / kerbs) are ignored by
the collision check; walls, other cars and obstacles still end the episode.

### Obstacles on the own circuit (tyres, cones, barriers, barrels, boxes)
`--obstacles N` places N props on the track (up to 3 m from the centre, at least 40 m apart,
new random layout every `--shuffle-every` finished episodes). Tyres are used if the CARLA build
has a tyre prop; the startup line `[obstacles] ...` lists the props actually used.
A model trained without obstacle sensing (30 values) can now continue with obstacles (39 values):
the network is copied and the 9 new inputs start with zero weight, so it first drives as before.
```powershell
python train_marl.py --track-csv tracks\circuit_centerline.csv --cars 4 --obstacles 8 --run-name race_4cars_obs --resume runs\race_4cars\final_model.zip --timesteps 1000000
python evaluate_marl.py runs\race_4cars_obs\final_model.zip --track-csv tracks\circuit_centerline.csv --cars 4 --obstacles 8 --camera bird --height 150 --max-height 300 --realtime
```

### Car characters (different cars, speeds, power, grip, mass)
`--characters random` gives every car a different character, re-drawn each episode: top speed
22-37 m/s, engine power x0.8-1.3, tyre grip x0.8-1.25, mass x0.85-1.35, plus a different car model
per grid slot. The policy sees its own car's character (4 extra observation values) so one shared
network learns to drive all of them. Faster cars meet slower ones, which creates overtaking.
Evaluation uses the named characters from `car_profiles.py` (`--characters fixed`):
car 0 Rocket, 1 Grip, 2 Balanced, 3 Heavy, 4 Sprinter, 5 Cruiser.
```powershell
python train_marl.py --track-csv tracks\circuit_centerline.csv --cars 6 --obstacles 8 --characters random --run-name race_6cars_char --resume runs\race_6cars_obs\final_model.zip --timesteps 2000000
python evaluate_marl.py runs\race_6cars_char\final_model.zip --track-csv tracks\circuit_centerline.csv --cars 6 --obstacles 8 --camera bird --height 35 --max-height 50 --realtime
```

### Overtaking rewards (v2)
The first characters model never overtook: the centre-line penalty kept cars in the middle and
every car contact ended the episode for both cars. Now: no centre-line penalty within 4 m of the
centre, overtaking +15 (being overtaken -5), and in a contact only the car behind is at fault
(-20, episode ends); the car hit from behind gets -2 and keeps racing. Continue training with a
lower learning rate for stability:
```powershell
python train_marl.py --track-csv tracks\circuit_centerline.csv --cars 6 --obstacles 24 --characters random --run-name race_overtake --resume runs\race_6cars_obs24\final_model.zip --timesteps 5000000 --lr 1e-4
```
