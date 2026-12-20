"""
Spawn race cars on the RaceTrack starting grid (behind the chequered line)
and optionally let them drive laps by following the track centreline.

Usage (CARLA must be running: press Play in the editor first):
    python spawn_cars.py                      # 6 cars, parked on the grid
    python spawn_cars.py --drive              # 6 cars that race around the track
    python spawn_cars.py --num 4 --drive --origin 0 0 0

--origin is the Location of TrackGenerator1 in METRES
(Details shows centimetres: X=1000 cm -> 10 m).

The RaceTrack map has no OpenDRIVE roads, so CARLA's autopilot / Traffic
Manager cannot drive here. --drive uses a simple pure-pursuit controller on
tracks/circuit_centerline.csv instead. Press Ctrl+C to stop; cars are removed.
"""
import argparse
import csv
import math
import os
import random
import sys

import carla

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(HERE, "tracks", "circuit_centerline.csv")

PREFERRED_CARS = [
    "vehicle.tesla.model3",
    "vehicle.audi.tt",
    "vehicle.mercedes.coupe_2020",
    "vehicle.dodge.charger_2020",
    "vehicle.ford.mustang",
    "vehicle.lincoln.mkz_2020",
    "vehicle.mini.cooper_s_2021",
    "vehicle.nissan.patrol_2021",
]
CAR_COLORS = ["255,0,0", "0,90,255", "255,200,0", "0,180,60", "255,255,255", "20,20,20", "255,100,0", "160,0,200"]


# --------------------------------------------------------------------- track
def load_centerline(path, origin, reverse):
    pts = []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            try:
                pts.append((float(row[0]) + origin[0], float(row[1]) + origin[1]))
            except (ValueError, IndexError):
                continue  # header
    if reverse:
        pts = [pts[0]] + pts[:0:-1]
    if len(pts) < 10:
        sys.exit(f"Centreline CSV has too few points: {path}")
    return pts


def heading_at(pts, i):
    n = len(pts)
    x0, y0 = pts[(i - 1) % n]
    x1, y1 = pts[(i + 1) % n]
    return math.atan2(y1 - y0, x1 - x0)


def grid_slots(pts, num, spacing_m, lateral_m):
    """Two-column staggered grid behind point 0 (the start line). CSV spacing is ~2 m."""
    step = max(1, round(spacing_m / 2.0))
    slots = []
    for k in range(num):
        idx = (-(4 + k * step)) % len(pts)  # first car ~8 m behind the line
        yaw = heading_at(pts, idx)
        side = lateral_m if k % 2 == 0 else -lateral_m
        # UE/CARLA: right of forward (cos, sin) is (-sin, cos)
        x = pts[idx][0] - math.sin(yaw) * side
        y = pts[idx][1] + math.cos(yaw) * side
        slots.append((idx, x, y, yaw, side))
    return slots


# ---------------------------------------------------------------- controller
class Follower:
    """Pure pursuit steering + curvature-limited speed on the centreline."""

    def __init__(self, vehicle, pts, idx, lane_offset, top_speed):
        self.v = vehicle
        self.pts = pts
        self.idx = idx
        self.lane = lane_offset
        self.top = top_speed
        phys = vehicle.get_physics_control()
        self.max_steer = math.radians(phys.wheels[0].max_steer_angle or 70.0)
        self.wheelbase = 2.8

    def nearest(self, x, y):
        n = len(self.pts)
        best, best_d = self.idx, float("inf")
        for k in range(-5, 30):
            j = (self.idx + k) % n
            d = (self.pts[j][0] - x) ** 2 + (self.pts[j][1] - y) ** 2
            if d < best_d:
                best, best_d = j, d
        self.idx = best
        return best

    def point(self, j):
        j %= len(self.pts)
        yaw = heading_at(self.pts, j)
        return (self.pts[j][0] - math.sin(yaw) * self.lane,
                self.pts[j][1] + math.cos(yaw) * self.lane)

    def control(self):
        tf = self.v.get_transform()
        vel = self.v.get_velocity()
        speed = math.hypot(vel.x, vel.y)
        x, y = tf.location.x, tf.location.y
        yaw = math.radians(tf.rotation.yaw)
        i = self.nearest(x, y)

        look = max(6.0, 0.8 * speed)                       # metres
        tx, ty = self.point(i + int(look / 2.0))
        dx, dy = tx - x, ty - y
        lx = math.cos(yaw) * dx + math.sin(yaw) * dy       # forward
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy      # right (+)
        L2 = max(lx * lx + ly * ly, 1.0)
        steer_angle = math.atan(2.0 * self.wheelbase * ly / L2)
        steer = max(-1.0, min(1.0, steer_angle / self.max_steer))

        # slow down for the sharpest bend in the next ~40 m
        max_turn = 0.0
        for k in range(0, 20, 2):
            a = heading_at(self.pts, i + k)
            b = heading_at(self.pts, i + k + 2)
            max_turn = max(max_turn, abs(math.atan2(math.sin(b - a), math.cos(b - a))))
        radius = 4.0 / max(max_turn, 1e-3)                 # 4 m between samples
        target = min(self.top, math.sqrt(5.0 * radius))    # 5 m/s^2 lateral

        err = target - speed
        throttle = max(0.0, min(1.0, 0.35 * err + 0.25))
        brake = max(0.0, min(1.0, -0.25 * err)) if err < -1.5 else 0.0
        if brake > 0:
            throttle = 0.0
        return carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)


# ---------------------------------------------------------------------- main
def pick_blueprints(lib, num):
    chosen = []
    for name in PREFERRED_CARS:
        found = lib.filter(name)
        if found:
            chosen.append(found[0])
    if not chosen:
        chosen = [b for b in lib.filter("vehicle.*")
                  if b.has_attribute("number_of_wheels") and int(b.get_attribute("number_of_wheels")) == 4]
    return [chosen[k % len(chosen)] for k in range(num)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--num", type=int, default=6, help="number of cars (default 6)")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--origin", type=float, nargs=3, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"),
                    help="TrackGenerator1 location in metres")
    ap.add_argument("--reverse", action="store_true", help="drive the other way round")
    ap.add_argument("--drive", action="store_true", help="make the cars drive laps")
    ap.add_argument("--speed", type=float, default=25.0, help="top speed in m/s (default 25 = 90 km/h)")
    ap.add_argument("--spacing", type=float, default=8.0, help="metres between grid rows")
    ap.add_argument("--lateral", type=float, default=2.5, help="metres left/right of the centre")
    args = ap.parse_args()

    pts = load_centerline(args.csv, args.origin, args.reverse)
    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()
    # Note: world.get_map() fails here because RaceTrack has no OpenDRIVE file; not needed.
    print("Connected to CARLA on", f"{args.host}:{args.port}")

    bps = pick_blueprints(world.get_blueprint_library(), args.num)
    cars, followers = [], []
    for k, (idx, x, y, yaw, side) in enumerate(grid_slots(pts, args.num, args.spacing, args.lateral)):
        bp = bps[k]
        if bp.has_attribute("color"):
            bp.set_attribute("color", CAR_COLORS[k % len(CAR_COLORS)])
        bp.set_attribute("role_name", f"racer_{k}")
        tf = carla.Transform(carla.Location(x=x, y=y, z=args.origin[2] + 0.6),
                             carla.Rotation(yaw=math.degrees(yaw)))
        car = world.try_spawn_actor(bp, tf)
        if car is None:
            print(f"  slot {k}: spawn failed (something in the way?)")
            continue
        cars.append(car)
        followers.append(Follower(car, pts, idx, side * 0.6,
                                  args.speed * random.uniform(0.85, 1.0)))
        print(f"  slot {k}: {bp.id} at ({x:.1f}, {y:.1f})")

    if not cars:
        sys.exit("No cars spawned. Check --origin and that the track is in the level.")

    # camera above the grid, looking forward
    x0, y0 = pts[0]
    yaw0 = heading_at(pts, 0)
    world.get_spectator().set_transform(carla.Transform(
        carla.Location(x=x0 - 35 * math.cos(yaw0), y=y0 - 35 * math.sin(yaw0), z=args.origin[2] + 18),
        carla.Rotation(pitch=-25, yaw=math.degrees(yaw0))))

    print(f"{len(cars)} cars on the grid. {'Racing' if args.drive else 'Parked'} - Ctrl+C to remove them.")
    try:
        while True:
            world.wait_for_tick()
            if args.drive:
                for f in followers:
                    f.v.apply_control(f.control())
    except KeyboardInterrupt:
        pass
    finally:
        client.apply_batch([carla.command.DestroyActor(c) for c in cars])
        print("Cars removed.")


if __name__ == "__main__":
    main()
