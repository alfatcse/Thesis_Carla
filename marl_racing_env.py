"""
marl_racing_env.py - Multi-car competitive racing in CARLA 0.9.16.

N cars (default 2) race on the same RaceTrack. Training uses parameter-sharing
self-play: ONE policy network drives every car, and each car is exposed to
Stable-Baselines3 as one slot of a vectorised environment (RacingVecEnv).
All cars live in the same CARLA world and are stepped with a single world.tick().

Observation per car (float32, 6 + 2*N_LOOKAHEAD + 4 = 30):
    [ego] speed/30, lateral/max_lateral, sin/cos heading error, previous action (2)
    [track] 10 upcoming track points in the car frame / 50 m
    [opponent] nearest opponent (by track gap):
        relative x, y in the car frame / 50 m
        relative speed (opp - ego) / 30
        track gap / 50 m  (positive = opponent ahead), clipped

Action per car: same as the single-agent env (steer, throttle_brake).

Reward per car per step:
    + progress along the track (m)
    - 0.05*|lateral| - 0.1*|steering change|
    + OVERTAKE_BONUS when overtaking, - OVERTAKE_BONUS when being overtaken
    car-to-car contact: -CAR_CONTACT_PENALTY (episode ends for that car)
    wall / object collision: -50, off track / wrong way: -20, stuck: -10

When one car's episode ends it is respawned on its own (away from the others);
the race continues for the other car(s).
"""
import math

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

import carla
from carla_racing_env import (LOOKAHEAD_OFFSETS, STUCK_GRACE_STEPS, STUCK_LIMIT_STEPS,
                              map_throttle_brake)
from track import RaceTrack

OVERTAKE_BONUS = 5.0
OVERTAKE_WINDOW_M = 30.0      # gap must stay within this range for a pass to count
SIDE_DEADZONE_M = 1.0         # |gap| below this counts as 'side by side' (no change of order)
CAR_CONTACT_PENALTY = 20.0
WALL_PENALTY = 50.0
RESPAWN_MIN_GAP_M = 30.0
CAR_COLORS = ["255,0,0", "0,90,255", "0,200,0", "255,200,0"]


class _Car:
    """Per-car bookkeeping."""

    def __init__(self, cid):
        self.cid = cid
        self.vehicle = None
        self.sensor = None
        self.reset_stats()

    def reset_stats(self):
        self.idx = 0
        self.steps = 0
        self.stuck_steps = 0
        self.distance = 0.0
        self.overtakes = 0
        self.overtaken = 0
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.side = 0          # +1 opponent ahead, -1 opponent behind, 0 unknown
        self.hit_car = False
        self.hit_world = False
        self.ep_return = 0.0


class MultiCarRacing:
    """CARLA world with N racing cars on one track (no RL-library dependency)."""

    def __init__(self, host="localhost", port=2000, town="Town04", spawn_index=0, n_cars=2,
                 delta_seconds=0.05, max_steps=4000, no_rendering=True, max_lateral=6.0,
                 start_gap_wp=6, vehicle_filter="vehicle.tesla.model3", follow_camera=False,
                 timeout=30.0, seed=None, camera="chase", bird_height=60.0, show_labels=False,
                 bird_max_height=120.0, camera_rotate=False, camera_smoothing=0.12,
                 respawn_mode="random"):
        self.n = n_cars
        self.max_steps = max_steps
        self.max_lateral = max_lateral
        self.start_gap_wp = start_gap_wp
        self.follow_camera = follow_camera
        self.camera = camera            # "chase" | "bird" | "track"
        self.bird_height = bird_height
        self.show_labels = show_labels
        self.bird_max_height = bird_max_height
        self.camera_rotate = camera_rotate    # False = fixed north-up view (no spinning)
        self.camera_smoothing = camera_smoothing
        self._cam = None                      # smoothed camera state [x, y, z, yaw]
        self.respawn_mode = respawn_mode      # "random" (training) or "behind" (close racing)
        self.rng = np.random.default_rng(seed)

        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)
        self.world = self.client.get_world()
        if not self.world.get_map().name.endswith(town):
            self.world = self.client.load_world(town)
        self._original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = delta_seconds
        settings.no_rendering_mode = no_rendering
        self.world.apply_settings(settings)

        self.map = self.world.get_map()
        self.track = RaceTrack(self.map, self.map.get_spawn_points()[spawn_index].location)
        print(f"[marl] track: {len(self.track)} waypoints, {self.track.length_m:.0f} m, "
              f"closed loop: {self.track.closed}, cars: {self.n}")

        lib = self.world.get_blueprint_library()
        self.vehicle_bp = lib.filter(vehicle_filter)[0]
        self.collision_bp = lib.find("sensor.other.collision")
        self.cars = [_Car(i) for i in range(self.n)]
        self.obs_dim = 6 + 2 * len(LOOKAHEAD_OFFSETS) + 4

    # ------------------------------------------------------------------ spawning
    def _start_transform(self, idx):
        tf = self.track.waypoints[idx].transform
        return carla.Transform(tf.location + carla.Location(z=0.5), tf.rotation)

    def _spawn(self, car, idx):
        for k in range(10):
            j = self.track._index(idx + 3 * k)
            try:
                self.vehicle_bp.set_attribute("color", CAR_COLORS[car.cid % len(CAR_COLORS)])
                self.vehicle_bp.set_attribute("role_name", f"racer_{car.cid}")
            except Exception:
                pass
            car.vehicle = self.world.try_spawn_actor(self.vehicle_bp, self._start_transform(j))
            if car.vehicle is not None:
                break
        if car.vehicle is None:
            raise RuntimeError(f"Could not spawn car {car.cid}")
        car.sensor = self.world.spawn_actor(self.collision_bp, carla.Transform(), attach_to=car.vehicle)
        car.sensor.listen(lambda ev, c=car: self._on_collision(c, ev))
        return j

    def _on_collision(self, car, event):
        other = getattr(event.other_actor, "type_id", "")
        if other.startswith("vehicle."):
            car.hit_car = True
        else:
            car.hit_world = True

    def _teleport(self, car, idx):
        car.vehicle.set_transform(self._start_transform(idx))
        car.vehicle.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        car.vehicle.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        car.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))

    def _free_index(self, car):
        """Random track index at least RESPAWN_MIN_GAP_M away from every other car."""
        others = [c.idx for c in self.cars if c is not car]
        upper = len(self.track) if self.track.closed else max(1, len(self.track) - 100)
        for _ in range(50):
            idx = int(self.rng.integers(0, upper))
            if all(abs(self.track.progress_delta(idx, o)) >= RESPAWN_MIN_GAP_M for o in others):
                return idx
        return idx

    def reset_all(self):
        """Start a new race: cars in a staggered grid, random order, random start point."""
        upper = len(self.track) if self.track.closed else max(1, len(self.track) - 150)
        start = int(self.rng.integers(0, upper))
        order = self.rng.permutation(self.n)
        for slot, cid in enumerate(order):
            car = self.cars[cid]
            idx = self.track._index(start + slot * self.start_gap_wp)
            if car.vehicle is None:
                idx = self._spawn(car, idx)
            else:
                self._teleport(car, idx)
            car.reset_stats()
            car.idx = idx
        for _ in range(10):
            for c in self.cars:
                c.vehicle.apply_control(carla.VehicleControl(brake=1.0))
            self.world.tick()
        for c in self.cars:
            c.vehicle.apply_control(carla.VehicleControl(brake=0.0))
            c.hit_car = c.hit_world = False
        states = [self._state(c) for c in self.cars]
        for c, (xy, _, _) in zip(self.cars, states):
            c.idx = self.track.nearest_index(xy, c.idx)
        self._refresh_sides()
        return np.stack([self._obs(c, states) for c in self.cars])

    def _behind_index(self, car):
        """Track index 16-26 m behind the nearest other car (keeps the cars racing together)."""
        others = [c for c in self.cars if c is not car]
        target = max(others, key=lambda c: c.distance)
        back = int(self.rng.integers(8, 14))
        idx = target.idx - back
        if not self.track.closed:
            idx = max(0, idx)
        return self.track._index(idx)

    def respawn(self, car):
        idx = self._behind_index(car) if self.respawn_mode == "behind" and self.n > 1 \
            else self._free_index(car)
        self._teleport(car, idx)
        car.reset_stats()
        car.idx = idx
        tf = self._start_transform(idx)
        return (np.array([tf.location.x, tf.location.y]), math.radians(tf.rotation.yaw), 0.0)

    # ------------------------------------------------------------------ state & obs
    @staticmethod
    def _state(car):
        tf = car.vehicle.get_transform()
        v = car.vehicle.get_velocity()
        return (np.array([tf.location.x, tf.location.y]), math.radians(tf.rotation.yaw),
                math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2))

    def _nearest_opponent(self, car):
        """(opponent car, signed track gap in m; positive = opponent ahead)."""
        best, best_gap = None, None
        for o in self.cars:
            if o is car:
                continue
            gap = self.track.progress_delta(car.idx, o.idx)
            if best is None or abs(gap) < abs(best_gap):
                best, best_gap = o, gap
        return best, best_gap

    @staticmethod
    def _side(gap):
        if gap is None or abs(gap) <= SIDE_DEADZONE_M:
            return 0
        return 1 if gap > 0 else -1

    def _refresh_sides(self):
        for c in self.cars:
            c.side = self._side(self._nearest_opponent(c)[1])

    def _obs(self, car, states):
        xy, yaw, speed = states[car.cid]
        lat = self.track.lateral_offset(xy, car.idx)
        head = self.track.heading_error(yaw, car.idx)
        look = self.track.lookahead_local(xy, yaw, car.idx, LOOKAHEAD_OFFSETS) / 50.0
        opp, gap = self._nearest_opponent(car)
        if opp is None:
            opp_feat = [0.0, 0.0, 0.0, 0.0]
        else:
            oxy, _, ospeed = states[opp.cid]
            d = oxy - xy
            c, s = math.cos(yaw), math.sin(yaw)
            opp_feat = [(d[0] * c + d[1] * s) / 50.0, (-d[0] * s + d[1] * c) / 50.0,
                        (ospeed - speed) / 30.0, float(np.clip(gap / 50.0, -2.0, 2.0))]
        obs = np.concatenate([[speed / 30.0, lat / self.max_lateral, math.sin(head), math.cos(head)],
                              car.prev_action, look.ravel(), opp_feat]).astype(np.float32)
        return np.clip(obs, -10.0, 10.0)

    # ------------------------------------------------------------------ stepping
    def step(self, actions):
        """Apply one action per car, tick once. Returns obs, rewards, terminated, truncated, infos.
        Cars whose episode ended are respawned; their returned obs is the post-respawn obs and
        the final obs is in infos[i]['terminal_observation']."""
        actions = np.clip(np.asarray(actions, dtype=np.float32), -1.0, 1.0)
        for car, a in zip(self.cars, actions):
            throttle, brake = map_throttle_brake(float(a[1]))
            car.vehicle.apply_control(carla.VehicleControl(throttle=throttle, brake=brake,
                                                           steer=float(a[0])))
        self.world.tick()
        if self.follow_camera:
            self._update_spectator()

        states = [self._state(c) for c in self.cars]
        rewards = np.zeros(self.n, dtype=np.float32)
        terminated = np.zeros(self.n, dtype=bool)
        truncated = np.zeros(self.n, dtype=bool)
        infos = [{} for _ in range(self.n)]
        lat_head = []

        # 1) progress for all cars first (gaps need everyone's new index)
        for car, a, (xy, yaw, speed) in zip(self.cars, actions, states):
            new_idx = self.track.nearest_index(xy, car.idx)
            progress = self.track.progress_delta(car.idx, new_idx)
            car.idx = new_idx
            car.distance += progress
            car.steps += 1
            steer_change = abs(float(a[0]) - float(car.prev_action[0]))
            car.prev_action = a
            lat = self.track.lateral_offset(xy, car.idx)
            head = self.track.heading_error(yaw, car.idx)
            lat_head.append((lat, head, speed))
            rewards[car.cid] = progress - 0.05 * abs(lat) - 0.1 * steer_change

        # 2) overtakes, collisions, termination
        for car in self.cars:
            lat, head, speed = lat_head[car.cid]
            _, gap = self._nearest_opponent(car)
            side = self._side(gap)
            if side != 0:     # side by side keeps the previous order (hysteresis against jitter)
                if gap is not None and abs(gap) < OVERTAKE_WINDOW_M and car.side == -side:
                    if side < 0:      # opponent was ahead, is now clearly behind
                        rewards[car.cid] += OVERTAKE_BONUS
                        car.overtakes += 1
                    else:
                        rewards[car.cid] -= OVERTAKE_BONUS
                        car.overtaken += 1
                car.side = side

            reason = ""
            if car.hit_world:
                rewards[car.cid] -= WALL_PENALTY
                reason = "collision_wall"
            elif car.hit_car:
                rewards[car.cid] -= CAR_CONTACT_PENALTY
                reason = "collision_car"
            elif abs(lat) > self.max_lateral:
                rewards[car.cid] -= 20.0
                reason = "off_track"
            elif abs(head) > math.radians(90):
                rewards[car.cid] -= 20.0
                reason = "wrong_way"
            elif self.track.at_end(car.idx, margin=max(LOOKAHEAD_OFFSETS)):
                reason = "finished"
            car.stuck_steps = car.stuck_steps + 1 if speed < 1.0 else 0
            if not reason and car.steps > STUCK_GRACE_STEPS and car.stuck_steps > STUCK_LIMIT_STEPS:
                rewards[car.cid] -= 10.0
                reason = "stuck"
            terminated[car.cid] = bool(reason)
            if not reason and car.steps >= self.max_steps:
                truncated[car.cid] = True
                reason = "time_limit"
            car.ep_return += float(rewards[car.cid])
            infos[car.cid] = {"car": car.cid, "distance": car.distance,
                              "laps": car.distance / self.track.length_m, "speed_kmh": speed * 3.6,
                              "overtakes": car.overtakes, "overtaken": car.overtaken, "reason": reason}

        obs = np.stack([self._obs(c, states) for c in self.cars])

        # 3) respawn cars whose episode ended
        for car in self.cars:
            if terminated[car.cid] or truncated[car.cid]:
                infos[car.cid]["terminal_observation"] = obs[car.cid].copy()
                infos[car.cid]["TimeLimit.truncated"] = bool(truncated[car.cid] and not terminated[car.cid])
                states[car.cid] = self.respawn(car)
        for car in self.cars:
            car.hit_car = car.hit_world = False
        if (terminated | truncated).any():
            self._refresh_sides()
            obs = np.stack([self._obs(c, states) for c in self.cars])
        return obs, rewards, terminated, truncated, infos

    def leader(self):
        return max(self.cars, key=lambda c: c.distance)

    def _update_spectator(self):
        spectator = self.world.get_spectator()
        if self.camera == "track":
            # whole track from straight above (height from the track's size)
            mn, mx = self.track.points.min(axis=0), self.track.points.max(axis=0)
            cx, cy = (mn + mx) / 2.0
            span = float(max(mx - mn))
            loc = carla.Location(x=float(cx), y=float(cy), z=max(80.0, 0.9 * span))
            spectator.set_transform(carla.Transform(loc, carla.Rotation(pitch=-90, yaw=0)))
        elif self.camera == "bird":
            # straight down above the middle of all cars; rises when they are far apart,
            # but never above bird_max_height (then it just follows the leader)
            locs = [c.vehicle.get_transform().location for c in self.cars]
            cx = sum(l.x for l in locs) / len(locs)
            cy = sum(l.y for l in locs) / len(locs)
            spread = max(math.hypot(l.x - cx, l.y - cy) for l in locs)
            z = max(self.bird_height, 1.6 * spread + 20.0)
            lead_tf = self.leader().vehicle.get_transform()
            if z > self.bird_max_height:
                cx, cy, z = lead_tf.location.x, lead_tf.location.y, self.bird_height
            yaw = lead_tf.rotation.yaw if self.camera_rotate else -90.0
            target = np.array([cx, cy, z, yaw])
            if self._cam is None:
                self._cam = target
            else:
                a = self.camera_smoothing
                d = target - self._cam
                d[3] = (d[3] + 180.0) % 360.0 - 180.0      # shortest way round for the angle
                self._cam = self._cam + a * d
            x, y, z, yaw = (float(v) for v in self._cam)
            spectator.set_transform(carla.Transform(carla.Location(x=x, y=y, z=z),
                                                    carla.Rotation(pitch=-90, yaw=yaw)))
        else:
            tf = self.leader().vehicle.get_transform()
            fwd = tf.get_forward_vector()
            loc = tf.location - carla.Location(x=14 * fwd.x, y=14 * fwd.y) + carla.Location(z=7)
            spectator.set_transform(carla.Transform(loc, carla.Rotation(pitch=-20, yaw=tf.rotation.yaw)))
        if self.show_labels:
            self._draw_labels()

    def _draw_labels(self):
        """Floating 'CAR 0 / CAR 1' labels in the car colours (visible from the bird view)."""
        try:
            for c in self.cars:
                r, g, b = (int(v) for v in CAR_COLORS[c.cid % len(CAR_COLORS)].split(","))
                loc = c.vehicle.get_transform().location + carla.Location(z=4.0)
                self.world.debug.draw_string(loc, f"CAR {c.cid}", draw_shadow=True,
                                             color=carla.Color(r, g, b), life_time=0.12)
        except Exception:
            pass

    def close(self):
        try:
            for c in self.cars:
                if c.sensor is not None:
                    c.sensor.stop()
                    c.sensor.destroy()
                if c.vehicle is not None:
                    c.vehicle.destroy()
            self.world.apply_settings(self._original_settings)
        except Exception as e:
            print(f"[marl] close warning: {e}")


class RacingVecEnv(VecEnv):
    """Exposes each car as one environment slot so a single SB3 policy drives all cars
    (parameter-sharing self-play)."""

    render_mode = None

    def __init__(self, **kwargs):
        self.race = MultiCarRacing(**kwargs)
        obs_space = spaces.Box(-10.0, 10.0, shape=(self.race.obs_dim,), dtype=np.float32)
        act_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        super().__init__(self.race.n, obs_space, act_space)
        self._actions = None

    def reset(self):
        self.reset_infos = [{} for _ in range(self.num_envs)]
        return self.race.reset_all()

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        obs, rew, term, trunc, infos = self.race.step(self._actions)
        return obs, rew, term | trunc, infos

    def close(self):
        self.race.close()

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name) for _ in self._get_indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        return [getattr(self, method_name)(*method_args, **method_kwargs)
                for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False for _ in self._get_indices(indices)]
