"""
obstacles.py - Static obstacles (cones, barriers, boxes) placed on the race track.

The obstacles are CARLA props spawned once and then moved with set_transform when the
layout is reshuffled (re-creating actors all the time is slow and can upset CARLA).
Each obstacle sits on the track at a track index and a sideways offset from the centre
line, always leaving room to pass on the other side.

Used by MultiCarRacing (marl_racing_env.py); has no RL-library dependency.
"""
import math

import numpy as np

try:
    import carla
except ImportError:  # allows unit tests without CARLA installed
    carla = None

# Props used in turn round the track. Patterns with * match every prop of that kind; the ones
# missing in a CARLA version are skipped (the startup line prints which props were found).
OBSTACLE_BLUEPRINTS = [
    "static.prop.*tire*",          # tyres / tyre stacks
    "static.prop.*tyre*",
    "static.prop.trafficcone01",
    "static.prop.constructioncone",
    "static.prop.streetbarrier",
    "static.prop.*barrel*",
    "static.prop.box01",
    "static.prop.trafficwarning",
    "static.prop.warningconstruction",
]
OBSTACLE_MIN_SPACING_M = 40.0   # minimum track distance between two obstacles
OBSTACLE_CAR_CLEARANCE_M = 25.0  # no obstacle this close (along the track) to a car when placed
OBSTACLE_MAX_OFFSET_M = 3.0     # sideways offset from the centre line, in [-max, +max]
PARKING_Z = -500.0              # unused obstacles are parked far below the map


class Obstacle:
    def __init__(self, actor, type_id):
        self.actor = actor
        self.type_id = type_id
        self.idx = None          # track index, None = not on the track
        self.offset = 0.0        # metres right of the centre line
        self.xy = np.zeros(2)

    @property
    def active(self):
        return self.idx is not None


class ObstacleManager:
    def __init__(self, world, track, n_obstacles, rng, max_offset=OBSTACLE_MAX_OFFSET_M):
        self.world = world
        self.track = track
        self.n = n_obstacles
        self.rng = rng
        self.max_offset = max_offset
        self.obstacles = []
        if self.n > 0:
            self._spawn_actors()

    # ------------------------------------------------------------------ actors
    def _blueprints(self):
        lib = self.world.get_blueprint_library()
        bps, seen = [], set()
        for name in OBSTACLE_BLUEPRINTS:
            for bp in lib.filter(name):
                if bp.id not in seen:
                    seen.add(bp.id)
                    bps.append(bp)
        if not bps:
            raise RuntimeError("No obstacle props found in the blueprint library")
        return bps

    def _spawn_actors(self):
        bps = self._blueprints()
        for k in range(self.n):
            bp = bps[k % len(bps)]
            tf = carla.Transform(carla.Location(x=0.0, y=0.0, z=PARKING_Z - 10.0 * k))
            actor = self.world.try_spawn_actor(bp, tf)
            if actor is None:
                print(f"[obstacles] could not spawn {bp.id}, skipped")
                continue
            try:
                actor.set_simulate_physics(False)   # fixed in place, cars cannot push it away
            except Exception:
                pass
            self.obstacles.append(Obstacle(actor, bp.id))
        print(f"[obstacles] {len(self.obstacles)} obstacles: "
              f"{sorted(set(o.type_id for o in self.obstacles))}")

    def is_obstacle_actor(self, actor):
        aid = getattr(actor, "id", None)
        return any(o.actor.id == aid for o in self.obstacles)

    # ------------------------------------------------------------------ layout
    def _xy_at(self, idx, offset):
        """World position `offset` metres right of the centre line at track index idx."""
        p0 = self.track.points[idx]
        yaw = self.track.yaws[idx]
        right = np.array([-math.sin(yaw), math.cos(yaw)])   # CARLA: y points right
        return p0 + offset * right

    def _place(self, obs, idx, offset):
        obs.idx, obs.offset = idx, offset
        obs.xy = self._xy_at(idx, offset)
        if obs.actor is None:      # unit tests
            return
        wp_tf = self.track.transform_at(idx)
        loc = carla.Location(x=float(obs.xy[0]), y=float(obs.xy[1]), z=wp_tf.location.z + 0.05)
        rot = carla.Rotation(yaw=wp_tf.rotation.yaw + float(self.rng.uniform(-20, 20)))
        obs.actor.set_transform(carla.Transform(loc, rot))

    def _park(self, obs, k):
        obs.idx = None
        if obs.actor is not None:
            obs.actor.set_transform(carla.Transform(carla.Location(x=0.0, y=0.0, z=PARKING_Z - 10.0 * k)))

    def shuffle(self, car_indices=()):
        """New random layout, spread round the track and away from the cars."""
        placed = []
        n_track = len(self.track)
        for k, obs in enumerate(self.obstacles):
            for _ in range(100):
                idx = int(self.rng.integers(0, n_track))
                if self.track.at_end(idx, margin=50):
                    continue
                if any(abs(self.track.progress_delta(idx, p)) < OBSTACLE_MIN_SPACING_M for p in placed):
                    continue
                if any(abs(self.track.progress_delta(c, idx)) < OBSTACLE_CAR_CLEARANCE_M for c in car_indices):
                    continue
                offset = float(self.rng.uniform(-self.max_offset, self.max_offset))
                self._place(obs, idx, offset)
                placed.append(idx)
                break
            else:           # no free spot found (very short track): leave it off the track
                self._park(obs, k)

    def near(self, idx, margin_m):
        """True if an obstacle is within margin_m (along the track) of track index idx."""
        return any(o.active and abs(self.track.progress_delta(idx, o.idx)) < margin_m
                   for o in self.obstacles)

    # ------------------------------------------------------------------ sensing
    def ahead(self, car_idx, k, max_dist_m):
        """Up to k active obstacles ahead of the car, nearest first: list of (obstacle, gap_m)."""
        found = []
        for o in self.obstacles:
            if not o.active:
                continue
            gap = self.track.progress_delta(car_idx, o.idx)
            if 0.0 <= gap <= max_dist_m:
                found.append((o, gap))
        found.sort(key=lambda t: t[1])
        return found[:k]

    def features(self, xy, yaw, car_idx, k=3, max_dist_m=60.0):
        """Observation part for the nearest k obstacles ahead, 3 values each:
        x forward / 50 m, y right / 50 m (car frame), and 1.0 if the slot holds an obstacle.
        Empty slots are (max_dist/50, 0, 0) = 'nothing within range'."""
        feats = []
        c, s = math.cos(yaw), math.sin(yaw)
        for o, _ in self.ahead(car_idx, k, max_dist_m):
            d = o.xy - np.asarray(xy)
            feats += [(d[0] * c + d[1] * s) / 50.0, (-d[0] * s + d[1] * c) / 50.0, 1.0]
        while len(feats) < 3 * k:
            feats += [max_dist_m / 50.0, 0.0, 0.0]
        return feats

    def destroy(self):
        for o in self.obstacles:
            try:
                o.actor.destroy()
            except Exception:
                pass
        self.obstacles = []
