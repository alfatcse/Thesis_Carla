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
    [obstacles] only with obstacle_obs=True (+9 -> 39 values):
        nearest 3 obstacles ahead (within 60 m): x, y in the car frame / 50 m, present flag

Action per car: same as the single-agent env (steer, throttle_brake).

Reward per car per step:
    + progress along the track (m)
    - 0.05*(|lateral| - 4 m, only beyond 4 m) - 0.1*|steering change|
    + OVERTAKE_BONUS (15) when overtaking, - OVERTAKEN_PENALTY (5) when being overtaken
    car-to-car contact: the car behind is at fault: -CAR_CONTACT_PENALTY (episode ends);
                        the car hit from behind: -FRONT_CONTACT_PENALTY (keeps racing)
    wall / object collision: -50, off track / wrong way: -20, stuck: -10
    obstacle hit: -OBSTACLE_PENALTY (episode ends), obstacle passed cleanly: +OBSTACLE_PASS_BONUS

Obstacles (cones, barriers, boxes) are placed on the track by obstacles.py and are moved to a
new random layout every `obstacle_shuffle_every` finished episodes. Traffic lights are switched
to green and frozen, so they never stop the cars.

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
from obstacles import ObstacleManager
import car_profiles as cp
from track import RaceTrack

OVERTAKE_BONUS = 15.0          # passing a car (was 5: too small to be worth the risk)
OVERTAKEN_PENALTY = 5.0        # being passed
LATERAL_FREE_M = 4.0           # no centre-line penalty within this distance (room to pass)
FRONT_CONTACT_PENALTY = 2.0    # car hit from behind: small penalty, keeps racing
OVERTAKE_WINDOW_M = 30.0      # gap must stay within this range for a pass to count
SIDE_DEADZONE_M = 1.0         # |gap| below this counts as 'side by side' (no change of order)
CAR_CONTACT_PENALTY = 20.0
WALL_PENALTY = 50.0
RESPAWN_MIN_GAP_M = 30.0
CRASH_COOLDOWN_STEPS = 40     # respawn 'none': 2 s after a crash in which the car recovers by itself
RESPAWN_CLEAR_M = 30.0       # 'behind' respawn: at least this far (along the track) from every car
CAR_COLORS = ["255,0,0", "0,90,255", "0,200,0", "255,200,0", "255,255,255", "160,0,200"]
OBSTACLE_PENALTY = 30.0
OBSTACLE_PASS_BONUS = 1.0
OBSTACLE_SLOTS = 3            # obstacles ahead each car can 'see'
OBSTACLE_RANGE_M = 60.0       # how far ahead it can see them
OBSTACLE_RESPAWN_CLEARANCE_M = 20.0
BASE_OBS = 30                 # ego + track + nearest opponent


def obs_layout(obstacle_obs, char_obs):
    """Observation segments in order: {name: (start, length)}."""
    segs = [("base", BASE_OBS)]
    if obstacle_obs:
        segs.append(("obstacles", 3 * OBSTACLE_SLOTS))
    if char_obs:
        segs.append(("character", cp.CHAR_FEATURES))
    out, start = {}, 0
    for name, n in segs:
        out[name] = (start, n)
        start += n
    return out


def obs_flags(dim):
    """(obstacle_obs, char_obs) of a model from its observation size (30/39/34/43)."""
    for o in (False, True):
        for c in (False, True):
            if sum(n for _, n in obs_layout(o, c).values()) == dim:
                return o, c
    raise ValueError(f"unknown observation size {dim}")


class _Car:
    """Per-car bookkeeping."""

    def __init__(self, cid):
        self.cid = cid
        self.vehicle = None
        self.sensor = None
        self.profile = cp.profile_for(cid)
        self.last_crash_xy = None   # respawn 'none': where the last crash happened
        self.stalls = 0             # crashes in a row without getting away from that spot
        self.base_physics = None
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
        self.order = {}        # opponent cid -> +1 ahead / -1 behind (within the overtake window)
        self.cooldown = 0      # respawn 'none': steps left in which a new crash is not counted
        self.hit_car = False
        self.hit_car_id = None
        self.hit_world = False
        self.hit_obstacle = False
        self.obstacle_hits = 0
        self.obstacles_passed = 0
        self.obstacle_gaps = {}  # obstacle -> last track gap (for 'passed' detection)
        self.ep_return = 0.0


class MultiCarRacing:
    """CARLA world with N racing cars on one track (no RL-library dependency)."""

    def __init__(self, host="localhost", port=2000, town="Town04", spawn_index=0, n_cars=2,
                 delta_seconds=0.05, max_steps=4000, no_rendering=True, max_lateral=6.0,
                 start_gap_wp=6, vehicle_filter="vehicle.tesla.model3", follow_camera=False,
                 timeout=30.0, seed=None, camera="chase", bird_height=60.0, show_labels=False,
                 bird_max_height=120.0, camera_rotate=False, camera_smoothing=0.12,
                 respawn_mode="random", n_obstacles=0, obstacle_obs=False,
                 obstacle_shuffle_every=20, freeze_traffic_lights=True,
                 track_csv=None, track_origin=(0.0, 0.0, 0.0), characters="off"):
        self.n = n_cars
        if characters not in ("off", "fixed", "random"):
            raise ValueError("characters must be off, fixed or random")
        self.characters = characters
        # a label is redrawn every step; keep it a bit less than one step so no old copies trail
        self.label_life = 0.6 * delta_seconds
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
        self.follow_car = None                # camera follows this car id (None = leader / all)
        self.respawn_mode = respawn_mode      # "random" (training) or "behind" (close racing)
        self.rng = np.random.default_rng(seed)

        self.client = carla.Client(host, port)
        self.client.set_timeout(timeout)
        self.world = self.client.get_world()
        # A custom track (RaceTrack level from TrackGenerator) has no OpenDRIVE file, so
        # world.get_map() would fail: use the world that is already running and the CSV centreline.
        if track_csv is None and not self.world.get_map().name.endswith(town):
            self.world = self.client.load_world(town)
        self._original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = delta_seconds
        settings.no_rendering_mode = no_rendering
        self.world.apply_settings(settings)

        if freeze_traffic_lights:
            self._freeze_traffic_lights()

        if track_csv is not None:
            self.map = None
            self.track = RaceTrack.from_csv(track_csv, origin=track_origin)
        else:
            self.map = self.world.get_map()
            self.track = RaceTrack(self.map, self.map.get_spawn_points()[spawn_index].location)
        print(f"[marl] track: {len(self.track)} waypoints, {self.track.length_m:.0f} m, "
              f"closed loop: {self.track.closed}, cars: {self.n}")

        # obstacles (the observation gets the obstacle part if obstacle_obs, even with 0 obstacles,
        # so a model trained without obstacles can continue training with them)
        self.obstacle_obs = obstacle_obs or n_obstacles > 0
        self.obstacle_shuffle_every = max(1, obstacle_shuffle_every)
        self._episodes_since_shuffle = 0
        self.obstacles = ObstacleManager(self.world, self.track, n_obstacles, self.rng)

        lib = self.world.get_blueprint_library()
        self._lib = lib
        self.vehicle_bp = lib.filter(vehicle_filter)[0]
        self.collision_bp = lib.find("sensor.other.collision")
        self.cars = [_Car(i) for i in range(self.n)]
        self.char_obs = characters != "off"
        self.layout = obs_layout(self.obstacle_obs, self.char_obs)
        self.obs_dim = sum(n for _, n in self.layout.values())
        if self.char_obs:
            for c in self.cars:
                print(f"[marl] car {c.cid}: {c.profile.describe()}"
                      + ("  (physics randomised every episode)" if characters == "random" else ""))

    def _freeze_traffic_lights(self):
        """All traffic lights green and frozen: a race track has no signals."""
        lights = self.world.get_actors().filter("traffic.traffic_light*")
        for tl in lights:
            try:
                tl.set_state(carla.TrafficLightState.Green)
                tl.set_green_time(1e6)
                tl.freeze(True)
            except Exception:
                pass
        if len(lights):
            print(f"[marl] {len(lights)} traffic lights set to green and frozen")

    # ------------------------------------------------------------------ spawning
    def _start_transform(self, idx):
        return self.track.transform_at(idx, z_offset=0.5)

    def _car_blueprint(self, car):
        if self.characters != "off":
            found = self._lib.filter(car.profile.blueprint)
            if found:
                return found[0]
            print(f"[marl] {car.profile.blueprint} not in this CARLA, car {car.cid} uses "
                  f"{self.vehicle_bp.id} with the {car.profile.name} physics")
        return self.vehicle_bp

    def _apply_character(self, car, new_random=False):
        """Apply the car's character (new random one in 'random' mode) to its physics."""
        if self.characters == "off" or car.vehicle is None:
            return
        if new_random and self.characters == "random":
            car.profile = cp.random_profile(self.rng, car.cid)
        try:
            if car.base_physics is None:
                car.base_physics = cp.base_physics(car.vehicle)
            cp.apply_physics(car.vehicle, car.base_physics, car.profile)
        except Exception as e:        # physics API differs: keep the top-speed limiter only
            if not getattr(self, "_physics_warned", False):
                print(f"[marl] could not change car physics ({e}); only the top speed differs")
                self._physics_warned = True

    def _spawn(self, car, idx):
        bp = self._car_blueprint(car)
        for k in range(10):
            j = self.track._index(idx + 3 * k)
            try:
                bp.set_attribute("color", CAR_COLORS[car.cid % len(CAR_COLORS)])
                bp.set_attribute("role_name", f"racer_{car.cid}")
            except Exception:
                pass
            car.vehicle = self.world.try_spawn_actor(bp, self._start_transform(j))
            if car.vehicle is not None:
                break
        if car.vehicle is None:
            raise RuntimeError(f"Could not spawn car {car.cid}")
        car.base_physics = None
        self._apply_character(car)
        car.sensor = self.world.spawn_actor(self.collision_bp, carla.Transform(), attach_to=car.vehicle)
        car.sensor.listen(lambda ev, c=car: self._on_collision(c, ev))
        return j

    def _on_collision(self, car, event):
        other = getattr(event.other_actor, "type_id", "")
        imp = event.normal_impulse
        if not other.startswith("vehicle.") and abs(imp.z) > 2.0 * math.hypot(imp.x, imp.y):
            return     # mostly vertical push = touching the road/kerb surface, not a crash
        if other.startswith("vehicle."):
            car.hit_car = True
            car.hit_car_id = getattr(event.other_actor, "id", None)
        elif self.obstacles.is_obstacle_actor(event.other_actor):
            car.hit_obstacle = True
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
            if all(abs(self.track.progress_delta(idx, o)) >= RESPAWN_MIN_GAP_M for o in others) \
                    and not self.obstacles.near(idx, OBSTACLE_RESPAWN_CLEARANCE_M):
                return idx
        return idx

    def _clear_of_obstacles(self, idx):
        """Move a start index backwards until no obstacle is close to it."""
        for _ in range(40):
            if not self.obstacles.near(idx, OBSTACLE_RESPAWN_CLEARANCE_M):
                return idx
            idx = self.track._index(idx - 3)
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
                if self.characters == "random":
                    self._apply_character(car, new_random=True)
            else:
                self._teleport(car, idx)
                self._apply_character(car, new_random=True)
            car.reset_stats()
            car.idx = idx
        self.obstacles.shuffle([c.idx for c in self.cars])
        self._episodes_since_shuffle = 0
        for _ in range(10):
            for c in self.cars:
                c.vehicle.apply_control(carla.VehicleControl(brake=1.0))
            self.world.tick()
        for c in self.cars:
            c.vehicle.apply_control(carla.VehicleControl(brake=0.0))
            c.hit_car = c.hit_world = c.hit_obstacle = False
            c.hit_car_id = None
        states = [self._state(c) for c in self.cars]
        for c, (xy, _, _) in zip(self.cars, states):
            c.idx = self.track.nearest_index(xy, c.idx)
        self._refresh_sides()
        return np.stack([self._obs(c, states) for c in self.cars])

    def _carry_on(self, car, state, reason):
        """respawn 'none': no teleport. The crash is counted (episode stats end here) but the
        car stays where it is and drives on. Only a car that cannot carry on by itself (still off
        the track or facing the wrong way after the recovery time, or stuck) is put back on the
        track at the SAME place, like a marshal would do."""
        idx = car.idx
        xy = np.asarray(state[0], dtype=float)
        # jammed: crashed again within 5 m of the last crash (e.g. pressed against an obstacle
        # or another car), so it is not getting free by itself
        if car.last_crash_xy is not None and float(np.hypot(*(xy - car.last_crash_xy))) < 5.0:
            car.stalls += 1
        else:
            car.stalls = 0
        car.last_crash_xy = xy.copy()
        car.reset_stats()
        car.idx = idx
        car.cooldown = CRASH_COOLDOWN_STEPS
        if reason in ("off_track", "wrong_way", "stuck") or car.stalls >= 2:
            if car.stalls >= 2:            # marshal moves the car just past what it is stuck on
                idx = self._free_spot_ahead(car, idx)
                car.stalls = 0
                car.last_crash_xy = None
            for o in self.cars:
                o.order.pop(car.cid, None)
            self._teleport(car, idx)
            tf = self._start_transform(idx)
            return (np.array([tf.location.x, tf.location.y]), math.radians(tf.rotation.yaw), 0.0)
        return state

    def _free_spot_ahead(self, car, idx):
        """Nearest track point ahead with no obstacle within 15 m and no car within 10 m."""
        for _ in range(200):
            idx = self.track._index(idx + 2)
            if self.obstacles.near(idx, 15.0):
                continue
            if any(abs(self.track.progress_delta(idx, o.idx)) < 10.0 for o in self.cars if o is not car):
                continue
            return idx
        return idx

    def _behind_index(self, car):
        """Track index 16-26 m behind the nearest other car (keeps the cars racing together)."""
        others = [c for c in self.cars if c is not car]
        target = max(others, key=lambda c: c.distance)
        back = int(self.rng.integers(8, 14))
        idx = target.idx - back
        # With more than 2 cars several crashed cars would land on the same spot, overlap and
        # crash again at once (a pile-up loop). Move further back until the spot is free.
        for _ in range(100):
            j = self.track._index(max(0, idx) if not self.track.closed else idx)
            if all(abs(self.track.progress_delta(j, o.idx)) >= RESPAWN_CLEAR_M for o in others):
                return j
            idx -= 4
        return self._free_index(car)

    def respawn(self, car):
        self._episodes_since_shuffle += 1
        if self._episodes_since_shuffle >= self.obstacle_shuffle_every:
            self.obstacles.shuffle([c.idx for c in self.cars if c is not car])
            self._episodes_since_shuffle = 0
            for c in self.cars:           # obstacles moved: forget the old 'just ahead' gaps
                c.obstacle_gaps = {}
        idx = self._behind_index(car) if self.respawn_mode == "behind" and self.n > 1 \
            else self._free_index(car)
        idx = self._clear_of_obstacles(idx)
        for o in self.cars:               # teleport is not a pass: forget the order with this car
            o.order.pop(car.cid, None)
        self._teleport(car, idx)
        self._apply_character(car, new_random=True)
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
        parts = [[speed / 30.0, lat / self.max_lateral, math.sin(head), math.cos(head)],
                 car.prev_action, look.ravel(), opp_feat]
        if self.obstacle_obs:
            parts.append(self.obstacles.features(xy, yaw, car.idx, OBSTACLE_SLOTS, OBSTACLE_RANGE_M))
        if self.char_obs:
            parts.append(car.profile.features())
        obs = np.concatenate(parts).astype(np.float32)
        return np.clip(obs, -10.0, 10.0)

    # ------------------------------------------------------------------ stepping
    def step(self, actions):
        """Apply one action per car, tick once. Returns obs, rewards, terminated, truncated, infos.
        Cars whose episode ended are respawned; their returned obs is the post-respawn obs and
        the final obs is in infos[i]['terminal_observation']."""
        actions = np.clip(np.asarray(actions, dtype=np.float32), -1.0, 1.0)
        speeds = [self._state(c)[2] for c in self.cars] if self.characters != "off" else None
        for car, a in zip(self.cars, actions):
            throttle, brake = map_throttle_brake(float(a[1]))
            if speeds is not None:
                throttle = cp.limit_throttle(throttle, speeds[car.cid], car.profile)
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
            # centre-line penalty only near the edge, so moving aside to pass costs nothing
            rewards[car.cid] = progress - 0.05 * max(0.0, abs(lat) - LATERAL_FREE_M) - 0.1 * steer_change
            rewards[car.cid] += OBSTACLE_PASS_BONUS * self._count_passed(car)

        # 2) overtakes, collisions, termination
        for car in self.cars:
            lat, head, speed = lat_head[car.cid]
            # Overtakes are tracked per opponent: the SAME car must go from clearly ahead to
            # clearly behind while both keep driving. A car teleported by a respawn is removed
            # from everyone's memory (see respawn), so a respawn never counts as a pass.
            for o in self.cars:
                if o is car:
                    continue
                gap = self.track.progress_delta(car.idx, o.idx)
                if abs(gap) >= OVERTAKE_WINDOW_M:
                    car.order.pop(o.cid, None)
                    continue
                side = self._side(gap)
                if side == 0:     # side by side keeps the previous order (hysteresis against jitter)
                    continue
                prev = car.order.get(o.cid)
                if prev == 1 and side == -1:      # o was ahead, is now clearly behind
                    rewards[car.cid] += OVERTAKE_BONUS
                    car.overtakes += 1
                elif prev == -1 and side == 1:
                    rewards[car.cid] -= OVERTAKEN_PENALTY
                    car.overtaken += 1
                car.order[o.cid] = side

            reason = ""
            recovering = car.cooldown > 0
            if recovering:                 # respawn 'none': still sorting itself out after a crash
                car.cooldown -= 1
                car.hit_car = car.hit_world = car.hit_obstacle = False
            if car.hit_obstacle:
                rewards[car.cid] -= OBSTACLE_PENALTY
                car.obstacle_hits += 1
                reason = "collision_obstacle"
            elif car.hit_world:
                rewards[car.cid] -= WALL_PENALTY
                reason = "collision_wall"
            elif car.hit_car and self._at_fault(car):
                rewards[car.cid] -= CAR_CONTACT_PENALTY      # ran into the car ahead: its fault
                reason = "collision_car"
            elif car.hit_car:
                rewards[car.cid] -= FRONT_CONTACT_PENALTY    # was hit from behind: keeps racing
            elif abs(lat) > self.max_lateral and not recovering:
                rewards[car.cid] -= 20.0
                reason = "off_track"
            elif abs(head) > math.radians(90) and not recovering:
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
                              "overtakes": car.overtakes, "overtaken": car.overtaken,
                              "obstacle_hits": car.obstacle_hits, "obstacles_passed": car.obstacles_passed,
                              "character": car.profile.name if self.char_obs else "",
                              "top_speed_kmh": car.profile.top_speed * 3.6 if self.char_obs else 0.0,
                              "reason": reason}

        obs = np.stack([self._obs(c, states) for c in self.cars])

        # 3) respawn cars whose episode ended
        for car in self.cars:
            if terminated[car.cid] or truncated[car.cid]:
                infos[car.cid]["terminal_observation"] = obs[car.cid].copy()
                infos[car.cid]["TimeLimit.truncated"] = bool(truncated[car.cid] and not terminated[car.cid])
                if self.respawn_mode == "none":
                    states[car.cid] = self._carry_on(car, states[car.cid], infos[car.cid]["reason"])
                else:
                    states[car.cid] = self.respawn(car)
        for car in self.cars:
            car.hit_car = car.hit_world = car.hit_obstacle = False
            car.hit_car_id = None
        if (terminated | truncated).any():
            self._refresh_sides()
            obs = np.stack([self._obs(c, states) for c in self.cars])
        return obs, rewards, terminated, truncated, infos

    def _at_fault(self, car):
        """A car-to-car contact is the fault of the car behind (the other car is ahead on track)."""
        other = next((o for o in self.cars if o is not car and o.vehicle is not None
                      and o.vehicle.id == car.hit_car_id), None)
        if other is None:
            return True
        return self.track.progress_delta(car.idx, other.idx) > -1.0   # other ahead or level

    def _count_passed(self, car):
        """Obstacles this car went past since the last step without hitting them."""
        passed = 0
        gaps = {}
        for o, gap in self.obstacles.ahead(car.idx, k=OBSTACLE_SLOTS, max_dist_m=OBSTACLE_RANGE_M):
            gaps[o] = gap
        for o, old_gap in car.obstacle_gaps.items():
            if o in gaps or not o.active:
                continue
            new_gap = self.track.progress_delta(car.idx, o.idx)
            # it was just ahead and is now just behind, and the car did not crash into it
            if old_gap < 10.0 and -15.0 < new_gap <= 0.0 and not car.hit_obstacle:
                passed += 1
        car.obstacles_passed += passed
        car.obstacle_gaps = gaps
        return passed

    def leader(self):
        return max(self.cars, key=lambda c: c.distance)

    def _camera_car(self):
        if self.follow_car is not None and 0 <= self.follow_car < self.n:
            return self.cars[self.follow_car]
        return self.leader()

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
            lead_tf = self._camera_car().vehicle.get_transform()
            if z > self.bird_max_height or self.follow_car is not None:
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
            tf = self._camera_car().vehicle.get_transform()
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
                text = f"CAR {c.cid} {c.profile.name}" if self.char_obs else f"CAR {c.cid}"
                self.world.debug.draw_string(loc, text, draw_shadow=True,
                                             color=carla.Color(r, g, b), life_time=self.label_life)
        except Exception:
            pass

    def close(self):
        try:
            self.obstacles.destroy()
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
