r"""
train_marl.py - Train 2 (or more) cars to race each other with shared-policy self-play PPO.

Start CARLA first (other PowerShell window):
    .\CarlaUE4.exe -quality-level=Low -ResX=800 -ResY=600 -windowed

Then:
    python train_marl.py --timesteps 1000000
    tensorboard --logdir runs
"""
import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import VecMonitor

from marl_racing_env import RacingVecEnv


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
    args = p.parse_args()

    log_dir = os.path.join("runs", args.run_name)
    os.makedirs(log_dir, exist_ok=True)
    env = RacingVecEnv(port=args.port, town=args.town, spawn_index=args.spawn_index, n_cars=args.cars,
                       no_rendering=not args.render, follow_camera=args.render)
    env = VecMonitor(env, os.path.join(log_dir, "monitor.csv"),
                     info_keywords=("car", "distance", "laps", "overtakes", "overtaken", "reason"))
    try:
        if args.resume:
            model = PPO.load(args.resume, env=env, tensorboard_log="runs")
        else:
            model = PPO(
                "MlpPolicy", env,
                n_steps=2048 // args.cars, batch_size=256, n_epochs=10,
                learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.005,
                policy_kwargs=dict(net_arch=[256, 256]),
                tensorboard_log="runs", device="cpu", verbose=1,
            )
        checkpoint = CheckpointCallback(save_freq=max(1, 100_000 // args.cars),
                                        save_path=os.path.join(log_dir, "checkpoints"),
                                        name_prefix="marl_racing")
        model.learn(total_timesteps=args.timesteps, callback=checkpoint,
                    tb_log_name=args.run_name, reset_num_timesteps=args.resume is None)
        model.save(os.path.join(log_dir, "final_model"))
        print(f"Saved model to {log_dir}/final_model.zip")
    finally:
        env.close()


if __name__ == "__main__":
    main()
