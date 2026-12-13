r"""
evaluate.py - Watch a trained model drive and print lap statistics.

Start CARLA with rendering (other terminal):
    .\CarlaUE4.exe -quality-level=Low -ResX=1280 -ResY=720 -windowed

Then:
    python evaluate.py runs/ppo_single/final_model.zip --episodes 5 6
"""
import argparse

import numpy as np
from stable_baselines3 import PPO

from carla_racing_env import CarlaRacingEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--town", default="Town04")
    p.add_argument("--spawn-index", type=int, default=0)
    args = p.parse_args()

    env = CarlaRacingEnv(port=args.port, town=args.town, spawn_index=args.spawn_index,
                         no_rendering=False, follow_camera=True, random_start=False)
    model = PPO.load(args.model, device="cpu")
    try:
        results = []
        for ep in range(args.episodes):
            obs, _ = env.reset()
            done, total, speeds = False, 0.0, []
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(action)
                total += r
                speeds.append(info["speed_kmh"])
                done = term or trunc
            results.append(info["distance"])
            print(f"episode {ep + 1}: reward {total:8.1f} | distance {info['distance']:7.1f} m | "
                  f"laps {info['laps']:.2f} | avg {np.mean(speeds):5.1f} km/h | end: {info['reason']}")
        print(f"mean distance: {np.mean(results):.1f} m")
    finally:
        env.close()


if __name__ == "__main__":
    main()
