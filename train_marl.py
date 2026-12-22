r"""
train_marl.py - Train 2 (or more) cars to race each other with shared-policy self-play PPO.

Start CARLA first (other PowerShell window):
    .\CarlaUE4.exe -quality-level=Low -ResX=800 -ResY=600 -windowed

Then:
    python train_marl.py --timesteps 1000000
    tensorboard --logdir runs

On your own circuit (open the RaceTrack level in the editor and press Play first):
    python train_marl.py --track-csv tracks\circuit_centerline.csv --cars 4 --run-name race_4cars

With obstacles (curriculum: first learn the track, then add obstacles):
    python train_marl.py --run-name marl_obs_stage1 --obstacle-obs --timesteps 1000000
    python train_marl.py --run-name marl_obs_stage2 --obstacles 6 \
        --resume runs\marl_obs_stage1\final_model.zip --timesteps 1000000
"""
import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import VecMonitor

from marl_racing_env import RacingVecEnv


def expand_inputs(old_policy, new_policy, old_dim, new_dim):
    """Copy all weights; first-layer weight matrices get zero columns for the new inputs.
    Each observation part (base / obstacles / character) is copied to its new position."""
    import torch
    from marl_racing_env import obs_layout, obs_flags
    old_lay, new_lay = obs_layout(*obs_flags(old_dim)), obs_layout(*obs_flags(new_dim))
    new_sd = new_policy.state_dict()
    for k, v in old_policy.state_dict().items():
        tgt = new_sd[k]
        if v.shape == tgt.shape:
            new_sd[k] = v.clone()
        elif v.dim() == 2 and v.shape[0] == tgt.shape[0] and v.shape[1] == old_dim:
            w = torch.zeros_like(tgt)
            for name, (s_old, n) in old_lay.items():
                if name not in new_lay:
                    raise SystemExit(f"the new run has no '{name}' inputs; add the matching option")
                s_new = new_lay[name][0]
                w[:, s_new:s_new + n] = v[:, s_old:s_old + n]
            new_sd[k] = w
        else:
            raise SystemExit(f"cannot expand parameter {k}: {tuple(v.shape)} -> {tuple(tgt.shape)}")
    new_policy.load_state_dict(new_sd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=1_000_000, help="total steps summed over all cars")
    p.add_argument("--cars", type=int, default=2)
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--town", default="Town04")
    p.add_argument("--spawn-index", type=int, default=0)
    p.add_argument("--run-name", default="marl_2cars")
    p.add_argument("--resume", default=None, help="path to a saved .zip model to continue training")
    p.add_argument("--render", action="store_true", help="show the simulation (slower)")
    p.add_argument("--obstacles", type=int, default=0, help="number of obstacles on the track")
    p.add_argument("--obstacle-obs", action="store_true",
                   help="give the cars obstacle sensing even with 0 obstacles (stage 1 of the curriculum)")
    p.add_argument("--track-csv", default=None,
                   help="race on a custom track (e.g. tracks/circuit_centerline.csv in the RaceTrack level) "
                        "instead of a CARLA town; start CARLA with that level first")
    p.add_argument("--origin", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"),
                   help="TrackGenerator1 location in metres (custom track only)")
    p.add_argument("--max-lateral", type=float, default=None,
                   help="metres from the centre line that count as off-track (default 6, custom track 7)")
    p.add_argument("--lr", type=float, default=3e-4,
                   help="learning rate (lower, e.g. 1e-4, when approx_kl / clip_fraction get large)")
    p.add_argument("--characters", choices=["off", "fixed", "random"], default="off",
                   help="different cars: 'random' = new top speed/power/grip/mass every episode "
                        "(recommended for training), 'fixed' = car i always the same character")
    p.add_argument("--shuffle-every", type=int, default=20,
                   help="move the obstacles to a new random layout every N finished episodes")
    args = p.parse_args()

    log_dir = os.path.join("runs", args.run_name)
    if os.path.exists(os.path.join(log_dir, "final_model.zip")) and not args.resume:
        raise SystemExit(f"{log_dir} already holds a trained model. Use another --run-name "
                         f"so it is not overwritten.")
    os.makedirs(log_dir, exist_ok=True)
    env = RacingVecEnv(port=args.port, town=args.town, spawn_index=args.spawn_index, n_cars=args.cars,
                       track_csv=args.track_csv, track_origin=tuple(args.origin),
                       max_lateral=args.max_lateral or (7.0 if args.track_csv else 6.0),
                       no_rendering=not args.render, follow_camera=args.render,
                       n_obstacles=args.obstacles, obstacle_obs=args.obstacle_obs,
                       obstacle_shuffle_every=args.shuffle_every, characters=args.characters)
    env = VecMonitor(env, os.path.join(log_dir, "monitor.csv"),
                     info_keywords=("car", "distance", "laps", "overtakes", "overtaken",
                                    "obstacle_hits", "obstacles_passed", "character",
                                    "top_speed_kmh", "reason"))
    try:
        if args.resume:
            old = PPO.load(args.resume, device="cpu")
            saved = old.observation_space.shape[0]
            new_dim = env.observation_space.shape[0]
            if saved == new_dim:
                model = PPO.load(args.resume, env=env, tensorboard_log="runs",
                                 custom_objects={"learning_rate": args.lr, "lr_schedule": lambda _: args.lr})
            elif saved < new_dim:
                # e.g. a 30-value model (no obstacle sensing) continues with obstacles (39 values):
                # same network, the new inputs start with zero weights, so it drives exactly as
                # before at first and then learns to use the obstacle information.
                print(f"Expanding {args.resume}: {saved} -> {new_dim} observation values "
                      f"(new inputs start with zero weight)")
                model = PPO("MlpPolicy", env, n_steps=old.n_steps, batch_size=old.batch_size,
                            n_epochs=old.n_epochs, learning_rate=args.lr, gamma=old.gamma,
                            gae_lambda=old.gae_lambda, clip_range=0.2, ent_coef=old.ent_coef,
                            policy_kwargs=old.policy_kwargs, tensorboard_log="runs",
                            device="cpu", verbose=1)
                expand_inputs(old.policy, model.policy, saved, new_dim)
                model.num_timesteps = old.num_timesteps
            else:
                raise SystemExit(f"{args.resume} expects {saved} observation values, this environment "
                                 f"gives {new_dim}. Add --obstacles/--obstacle-obs or --characters "
                                 f"to match the saved model.")
        else:
            model = PPO(
                "MlpPolicy", env,
                n_steps=2048 // args.cars, batch_size=256, n_epochs=10,
                learning_rate=args.lr, gamma=0.99, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.005,
                policy_kwargs=dict(net_arch=[256, 256]),
                tensorboard_log="runs", device="cpu", verbose=1,
            )
        checkpoint = CheckpointCallback(save_freq=max(1, 100_000 // args.cars),
                                        save_path=os.path.join(log_dir, "checkpoints"),
                                        name_prefix="marl_racing")
        try:
            model.learn(total_timesteps=args.timesteps, callback=checkpoint,
                        tb_log_name=args.run_name, reset_num_timesteps=args.resume is None)
        except KeyboardInterrupt:
            print("\nCtrl+C: training stopped early, saving the current model ...")
        model.save(os.path.join(log_dir, "final_model"))
        print(f"Saved model to {log_dir}/final_model.zip")
    finally:
        env.close()


if __name__ == "__main__":
    main()
