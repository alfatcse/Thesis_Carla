r"""
train_ppo.py - Train the single-agent PPO baseline.

Start CARLA first (other terminal):
    .\CarlaUE4.exe -quality-level=Low -ResX=800 -ResY=600 -windowed

Then:
    python train_ppo.py --timesteps 1000000
    tensorboard --logdir runs        # watch progress at http://localhost:6006
"""
import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor

from carla_racing_env import CarlaRacingEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--town", default="Town04")
    p.add_argument("--spawn-index", type=int, default=0)
    p.add_argument("--run-name", default="ppo_single")
    p.add_argument("--resume", default=None, help="path to a saved .zip model to continue training")
    p.add_argument("--render", action="store_true", help="show the simulation (slower)")
    p.add_argument("--check", action="store_true", help="run the Gymnasium env checker and exit")
    args = p.parse_args()

    env = CarlaRacingEnv(port=args.port, town=args.town, spawn_index=args.spawn_index,
                         no_rendering=not args.render, follow_camera=args.render)
    try:
        if args.check:
            check_env(env)
            print("Environment check passed.")
            return

        log_dir = os.path.join("runs", args.run_name)
        os.makedirs(log_dir, exist_ok=True)
        env = Monitor(env, log_dir, info_keywords=("distance", "laps", "reason"))

        if args.resume:
            model = PPO.load(args.resume, env=env, tensorboard_log="runs")
        else:
            model = PPO(
                "MlpPolicy", env,
                n_steps=2048, batch_size=256, n_epochs=10,
                learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                clip_range=0.2, ent_coef=0.005,
                policy_kwargs=dict(net_arch=[256, 256]),
                tensorboard_log="runs",
                device="cpu",  # small MLP: CPU is usually faster than GPU here; the GPU renders CARLA
                verbose=1,
            )

        checkpoint = CheckpointCallback(save_freq=50_000, save_path=os.path.join(log_dir, "checkpoints"),
                                        name_prefix="ppo_racing")
        model.learn(total_timesteps=args.timesteps, callback=checkpoint,
                    tb_log_name=args.run_name, reset_num_timesteps=args.resume is None)
        model.save(os.path.join(log_dir, "final_model"))
        print(f"Saved model to {log_dir}/final_model.zip")
    finally:
        env.close()


if __name__ == "__main__":
    main()
