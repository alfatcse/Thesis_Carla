r"""
evaluate_marl.py - Watch the trained cars race each other for a fixed time.

After a crash a car drives on from where it is (--respawn none, default); the crash is counted.
A car off the track or stuck is put back on the track at the same place. --respawn behind/random
teleport crashed cars instead (as in training).
Camera views (--camera):
    chase  follows the leading car from behind (default)
    bird   looks straight down on both cars (fixed north-up, smooth); zooms out when they
           are apart, up to --max-height, then follows the leader. --rotate turns with the car.
    track  fixed view of the whole track from high above

Start CARLA with a window first:
    .\CarlaUE4.exe -quality-level=Low -ResX=1280 -ResY=720 -windowed

On your own circuit (RaceTrack level, Play pressed in the editor):
    python evaluate_marl.py runs\race_4cars\final_model.zip --track-csv tracks\circuit_centerline.csv --cars 4 --camera bird --realtime

Then:
    python evaluate_marl.py runs\marl_2cars\final_model.zip --seconds 180 --realtime --camera bird
With obstacles (needs a model trained with obstacle sensing):
    python evaluate_marl.py runs\marl_obs_stage2\final_model.zip --obstacles 6 --camera bird --realtime
"""
import argparse
import time

import numpy as np
from stable_baselines3 import PPO

from marl_racing_env import MultiCarRacing, obs_flags


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--seconds", type=float, default=180.0, help="simulated race duration")
    p.add_argument("--cars", type=int, default=2)
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--town", default="Town04")
    p.add_argument("--spawn-index", type=int, default=0)
    p.add_argument("--realtime", action="store_true", help="slow down to real time for watching")
    p.add_argument("--camera", choices=["chase", "bird", "track"], default="chase")
    p.add_argument("--follow", type=int, default=None,
                   help="camera follows this car (0..cars-1) instead of the leader, e.g. --follow 1")
    p.add_argument("--height", type=float, default=60.0, help="minimum bird-view height in metres")
    p.add_argument("--max-height", type=float, default=120.0, help="maximum bird-view height")
    p.add_argument("--rotate", action="store_true", help="bird view turns with the leading car")
    p.add_argument("--respawn", choices=["none", "behind", "random"], default="none",
                   help="after a crash: 'none' = no teleport, the car drives on from where it is "
                        "(only put back on the track at the same place if it is off track or stuck); "
                        "'behind' = teleport behind the leader; 'random' = teleport anywhere")
    p.add_argument("--obstacles", type=int, default=0, help="number of obstacles on the track")
    p.add_argument("--track-csv", default=None,
                   help="race on a custom track (e.g. tracks/circuit_centerline.csv in the RaceTrack level) "
                        "instead of a CARLA town; start CARLA with that level first")
    p.add_argument("--origin", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"),
                   help="TrackGenerator1 location in metres (custom track only)")
    p.add_argument("--max-lateral", type=float, default=None,
                   help="metres from the centre line that count as off-track (default 6, custom track 7)")
    p.add_argument("--label-life", type=float, default=0.03,
                   help="seconds a CAR label stays visible (raise to 0.05 if labels flicker, lower if doubled)")
    p.add_argument("--characters", choices=["fixed", "random"], default="fixed",
                   help="for models trained with characters: 'fixed' = car 0 Rocket, car 1 Grip, ... "
                        "(see car_profiles.py), 'random' = new random car after every crash")
    p.add_argument("--shuffle-every", type=int, default=10**9,
                   help="new obstacle layout every N crashes (default: keep one layout)")
    args = p.parse_args()

    model = PPO.load(args.model, device="cpu")
    n_obs = model.observation_space.shape[0]
    obstacle_obs, char_obs = obs_flags(n_obs)   # what the model was trained to see
    if args.obstacles > 0 and not obstacle_obs:
        print("WARNING: this model was trained without obstacle sensing; it cannot see the obstacles.")

    race = MultiCarRacing(port=args.port, town=args.town, spawn_index=args.spawn_index,
                          track_csv=args.track_csv, track_origin=tuple(args.origin),
                          max_lateral=args.max_lateral or (7.0 if args.track_csv else 6.0),
                          n_cars=args.cars, no_rendering=False, follow_camera=True, max_steps=10**9,
                          camera=args.camera, bird_height=args.height, show_labels=True,
                          bird_max_height=args.max_height, camera_rotate=args.rotate,
                          respawn_mode=args.respawn, n_obstacles=args.obstacles if obstacle_obs else 0,
                          obstacle_obs=obstacle_obs, obstacle_shuffle_every=args.shuffle_every,
                          characters=args.characters if char_obs else "off")
    race.label_life = args.label_life
    race.follow_car = args.follow
    if args.obstacles > 0 and not obstacle_obs:
        print("         obstacles were not placed; train a model with --obstacle-obs / --obstacles first.")
    n_steps = int(args.seconds / 0.05)
    total = {c: dict(distance=0.0, overtakes=0, crashes=0, car_contacts=0, obstacle_hits=0,
                     obstacles_passed=0) for c in range(args.cars)}
    try:
        obs = race.reset_all()
        dist_now = np.zeros(args.cars)
        for step in range(1, n_steps + 1):
            t0 = time.time()
            actions, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, infos = race.step(actions)
            for i, info in enumerate(infos):
                dist_now[i] = info["distance"]
                if term[i] or trunc[i]:
                    total[i]["distance"] += info["distance"]
                    total[i]["overtakes"] += info["overtakes"]
                    total[i]["crashes"] += 1
                    total[i]["car_contacts"] += info["reason"] == "collision_car"
                    total[i]["obstacle_hits"] += info["obstacle_hits"]
                    total[i]["obstacles_passed"] += info["obstacles_passed"]
                    print(f"  t={step * 0.05:6.1f}s car {i} episode ended: {info['reason']} "
                          f"after {info['distance']:.0f} m -> "
                          + ("drives on" if args.respawn == "none" else f"respawned ({args.respawn})"))
            if step % 200 == 0:   # every 10 simulated seconds
                standing = " | ".join(
                    f"car {i}: {total[i]['distance'] + dist_now[i]:7.0f} m, "
                    f"{infos[i]['speed_kmh']:5.1f} km/h, overtakes {total[i]['overtakes'] + infos[i]['overtakes']}"
                    for i in range(args.cars))
                print(f"t={step * 0.05:6.1f}s  {standing}")
            if args.realtime:
                time.sleep(max(0.0, 0.05 - (time.time() - t0)))

        print("\n===== Race result =====")
        for i in range(args.cars):
            d = total[i]["distance"] + dist_now[i]
            if char_obs:
                print(f"car {i}: {race.cars[i].profile.describe()}")
            print(f"car {i}: total distance {d:7.0f} m ({d / race.track.length_m:.2f} laps), "
                  f"overtakes {total[i]['overtakes'] + infos[i]['overtakes']}, "
                  f"episodes ended {total[i]['crashes']} (car contacts {total[i]['car_contacts']}), "
                  f"obstacles passed {total[i]['obstacles_passed'] + infos[i]['obstacles_passed']}, "
                  f"obstacle hits {total[i]['obstacle_hits']}")
    finally:
        race.close()


if __name__ == "__main__":
    main()
