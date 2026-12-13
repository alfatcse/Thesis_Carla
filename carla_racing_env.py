"""
carla_racing_env.py - Single-agent racing environment (Gymnasium) for CARLA 0.9.16.

One car drives along a waypoint track (default: Town04 highway loop).
This is the single-agent baseline; the multi-agent version will reuse
RaceTrack and the same observation/reward design.

Observation (float32, 6 + 2*N_LOOKAHEAD):
    speed / 30 m/s
    lateral offset / max_lateral
    sin(heading error), cos(heading error)
    previous steer, previous throttle/brake
    N upcoming track points in the car's frame (x forward, y right) / 50 m

Action (float32, 2), both in [-1, 1]:
    steer
    throttle_brake  mapped asymmetrically so random exploration still drives forward:
                    [-0.6, 1]  -> throttle 0..1
                    [-1, -0.6) -> brake    1..0

Reward per step:
    + progress along the track in metres
    - 0.05 * |lateral offset|
    - 0.1  * |change in steering|      (smooth driving)
    - 50 on collision, - 20 off track / wrong way, - 10 stuck  (episode ends)
"""
import math
import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import carla
from track import RaceTrack

LOOKAHEAD_OFFSETS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]  # in waypoints (x2 m spacing -> 10..100 m)
BRAKE_THRESHOLD = -0.6      # throttle_brake below this value brakes, above it accelerates
STUCK_GRACE_STEPS = 100     # 5 s at 20 Hz before "stuck" can end an episode
STUCK_LIMIT_STEPS = 160     # 8 s below 1 m/s counts as stuck


def map_throttle_brake(tb):
    """Map one action value in [-1, 1] to (throttle, brake).
    Asymmetric on purpose: a random policy (mean 0) gives ~40% throttle and brakes only
    ~25% of the time, so the car actually moves early in training."""
    if tb >= BRAKE_THRESHOLD:
        return (tb - BRAKE_THRESHOLD) / (1.0 - BRAKE_THRESHOLD), 0.0
    return 0.0, (BRAKE_THRESHOLD - tb) / (1.0 + BRAKE_THRESHOLD)


class CarlaRacingEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, host="localhost", port=2000, town="Town04", spawn_index=0,
                 delta_seconds=0.05, max_steps=4000, no_rendering=True, random_start=True,
                 vehicle_filter="vehicle.tesla.model3", max_lateral=4.0, follow_camera=False,
                 timeout=30.0):
        super().__init__()
        self.delta_seconds = delta_seconds
        self.max_steps = max_steps
        self.random_start = random_start
        self.max_lateral = max_lateral
        self.follow_camera = follow_camera

        # --- connect to CARLA and set synchronous mode ---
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
        spawn_points = self.map.get_spawn_points()
        self.track = RaceTrack(self.map, spawn_points[spawn_index].location)
        print(f"[env] track: {len(self.track)} waypoints, {self.track.length_m:.0f} m, "
              f"closed loop: {self.track.closed}")

        self.vehicle_bp = self.world.get_blueprint_library().filter(vehicle_filter)[0]
        self.vehicle_bp.set_attribute("role_name", "hero")
        self.collision_bp = self.world.get_blueprint_library().find("sensor.other.collision")

        # --- spaces ---
        obs_dim = 6 + 2 * len(LOOKAHEAD_OFFSETS)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

        self.vehicle = None
        self.collision_sensor = None
        self._collided = False

    # ------------------------------------------------------------------ helpers
    def _destroy_actors(self):
        if self.collision_sensor is not None:
            self.collision_sensor.stop()
            self.collision_sensor.destroy()
            self.collision_sensor = None
        if self.vehicle is not None:
            self.vehicle.destroy()
            self.vehicle = None

    def _on_collision(self, event):
        self._collided = True

    def _vehicle_state(self):
        tf = self.vehicle.get_transform()
        v = self.vehicle.get_velocity()
        xy = np.array([tf.location.x, tf.location.y])
        yaw = math.radians(tf.rotation.yaw)
        speed = math.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2)
        return xy, yaw, speed

    def _get_obs(self, xy, yaw, speed):
        lat = self.track.lateral_offset(xy, self.idx)
        head = self.track.heading_error(yaw, self.idx)
        look = self.track.lookahead_local(xy, yaw, self.idx, LOOKAHEAD_OFFSETS) / 50.0
        obs = np.concatenate([
            [speed / 30.0, lat / self.max_lateral, math.sin(head), math.cos(head)],
            self.prev_action,
            look.ravel(),
        ]).astype(np.float32)
        return np.clip(obs, -10.0, 10.0), lat, head

    def _update_spectator(self):
        tf = self.vehicle.get_transform()
        fwd = tf.get_forward_vector()
        loc = tf.location - carla.Location(x=8 * fwd.x, y=8 * fwd.y) + carla.Location(z=4)
        self.world.get_spectator().set_transform(
            carla.Transform(loc, carla.Rotation(pitch=-15, yaw=tf.rotation.yaw)))

    # ------------------------------------------------------------------ gym API
    def _start_transform(self, idx):
        tf = self.track.waypoints[idx].transform
        return carla.Transform(tf.location + carla.Location(z=0.5), tf.rotation)

    def _spawn_vehicle(self, start):
        """Spawn the car and its collision sensor ONCE. Later resets only teleport the car:
        creating/destroying sensors every episode triggers a CARLA assertion on Windows
        ('session == _session.load()') and is also slow."""
        for k in range(10):
            idx = self.track._index(start + 5 * k)
            self.vehicle = self.world.try_spawn_actor(self.vehicle_bp, self._start_transform(idx))
            if self.vehicle is not None:
                break
        if self.vehicle is None:
            raise RuntimeError("Could not spawn vehicle on the track")
        self.collision_sensor = self.world.spawn_actor(
            self.collision_bp, carla.Transform(), attach_to=self.vehicle)
        self.collision_sensor.listen(self._on_collision)
        return idx

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        margin = max(LOOKAHEAD_OFFSETS) + 50
        upper = len(self.track) if self.track.closed else max(1, len(self.track) - margin)
        start = int(self.np_random.integers(0, upper)) if self.random_start else 0

        if self.vehicle is None:
            start = self._spawn_vehicle(start)
        else:
            # teleport the existing car back onto the track and stop it
            self.vehicle.set_transform(self._start_transform(start))
            self.vehicle.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
            self.vehicle.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, 0.0))

        # let the car settle on the ground
        for _ in range(10):
            self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
            self.world.tick()
        self.vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=0.0))
        self._collided = False

        self.idx = start
        self.steps = 0
        self.stuck_steps = 0
        self.distance = 0.0
        self.prev_action = np.zeros(2, dtype=np.float32)

        xy, yaw, speed = self._vehicle_state()
        self.idx = self.track.nearest_index(xy, self.idx)
        obs, _, _ = self._get_obs(xy, yaw, speed)
        return obs, {"start_index": start}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        steer, tb = float(action[0]), float(action[1])
        throttle, brake = map_throttle_brake(tb)
        self.vehicle.apply_control(carla.VehicleControl(
            throttle=throttle, brake=brake, steer=steer))
        self.world.tick()
        self.steps += 1
        if self.follow_camera:
            self._update_spectator()

        xy, yaw, speed = self._vehicle_state()
        new_idx = self.track.nearest_index(xy, self.idx)
        progress = self.track.progress_delta(self.idx, new_idx)
        self.idx = new_idx
        self.distance += progress

        steer_change = abs(steer - float(self.prev_action[0]))
        self.prev_action = action
        obs, lat, head = self._get_obs(xy, yaw, speed)

        reward = progress - 0.05 * abs(lat) - 0.1 * steer_change
        terminated, truncated, reason = False, False, ""

        if self._collided:
            reward -= 50.0
            terminated, reason = True, "collision"
        elif abs(lat) > self.max_lateral:
            reward -= 20.0
            terminated, reason = True, "off_track"
        elif abs(head) > math.radians(90):
            reward -= 20.0
            terminated, reason = True, "wrong_way"
        elif self.track.at_end(self.idx, margin=max(LOOKAHEAD_OFFSETS)):
            terminated, reason = True, "finished"

        self.stuck_steps = self.stuck_steps + 1 if speed < 1.0 else 0
        if not terminated and self.steps > STUCK_GRACE_STEPS and self.stuck_steps > STUCK_LIMIT_STEPS:
            reward -= 10.0
            terminated, reason = True, "stuck"

        if not terminated and self.steps >= self.max_steps:
            truncated, reason = True, "time_limit"

        info = {
            "distance": self.distance,
            "laps": self.distance / self.track.length_m,
            "speed_kmh": speed * 3.6,
            "lateral": lat,
            "reason": reason,
        }
        return obs, float(reward), terminated, truncated, info

    def close(self):
        try:
            self._destroy_actors()
            self.world.apply_settings(self._original_settings)
        except Exception as e:  # CARLA may already be gone
            print(f"[env] close warning: {e}")
