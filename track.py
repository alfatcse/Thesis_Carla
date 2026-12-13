"""
track.py - Race track built from CARLA waypoints.

Builds a route by following the road from a start point, always taking the
"straightest" branch at junctions. If the route comes back to the start
(e.g. the Town04 highway loop), it is marked as a closed loop so laps and
progress wrap around correctly.

Kept separate from the env so the multi-agent version can reuse it.
"""
import math

import numpy as np

try:
    import carla
except ImportError:  # allows unit tests without CARLA installed
    carla = None


def wrap_angle(rad):
    """Wrap an angle to [-pi, pi)."""
    return (rad + math.pi) % (2 * math.pi) - math.pi


def _wrap_deg(deg):
    return (deg + 180.0) % 360.0 - 180.0


class RaceTrack:
    def __init__(self, world_map, start_location, spacing=2.0, max_length=5000.0,
                 loop_tolerance=6.0, min_loop_length=300.0):
        self.spacing = spacing
        lane_type = carla.LaneType.Driving if carla is not None else None
        wp = world_map.get_waypoint(start_location, project_to_road=True, lane_type=lane_type)
        start_loc = wp.transform.location

        self.waypoints = [wp]
        self.closed = False
        for _ in range(int(max_length / spacing)):
            candidates = wp.next(spacing)
            if not candidates:
                break
            wp = self._straightest(wp, candidates)
            travelled = len(self.waypoints) * spacing
            if travelled > min_loop_length and wp.transform.location.distance(start_loc) < loop_tolerance:
                self.closed = True
                break
            self.waypoints.append(wp)

        self.points = np.array([[w.transform.location.x, w.transform.location.y] for w in self.waypoints])
        self.yaws = np.radians([w.transform.rotation.yaw for w in self.waypoints])
        self.lane_widths = np.array([w.lane_width for w in self.waypoints])

    @staticmethod
    def _straightest(current, candidates):
        yaw = current.transform.rotation.yaw
        return min(candidates, key=lambda w: abs(_wrap_deg(w.transform.rotation.yaw - yaw)))

    def __len__(self):
        return len(self.points)

    @property
    def length_m(self):
        return len(self) * self.spacing

    def _index(self, i):
        n = len(self)
        return i % n if self.closed else int(np.clip(i, 0, n - 1))

    def nearest_index(self, xy, hint=None, back=5, ahead=40):
        """Nearest waypoint index. With a hint, only searches a local window
        (fast, and avoids jumping to a parallel part of the track)."""
        if hint is None:
            candidates = np.arange(len(self))
        else:
            candidates = np.array([self._index(hint + k) for k in range(-back, ahead)])
        d = np.linalg.norm(self.points[candidates] - np.asarray(xy), axis=1)
        return int(candidates[int(np.argmin(d))])

    def lateral_offset(self, xy, idx):
        """Signed distance to the centre line (positive = right of the lane, CARLA y-right convention)."""
        p0 = self.points[idx]
        p1 = self.points[self._index(idx + 1)] if (self.closed or idx + 1 < len(self)) else p0
        d = p1 - p0
        if np.linalg.norm(d) < 1e-6:  # last point of an open track
            yaw = self.yaws[idx]
            d = np.array([math.cos(yaw), math.sin(yaw)])
        d = d / np.linalg.norm(d)
        right = np.array([-d[1], d[0]])
        return float(np.dot(np.asarray(xy) - p0, right))

    def heading_error(self, yaw_rad, idx):
        return wrap_angle(yaw_rad - self.yaws[idx])

    def progress_delta(self, old_idx, new_idx):
        """Metres travelled along the track between two indices (negative = backwards)."""
        d = new_idx - old_idx
        if self.closed:
            n = len(self)
            d = (d + n // 2) % n - n // 2
        return d * self.spacing

    def lookahead_local(self, xy, yaw_rad, idx, offsets):
        """Upcoming track points expressed in the vehicle frame (x forward, y right)."""
        pts = self.points[[self._index(idx + k) for k in offsets]] - np.asarray(xy)
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        local_x = pts[:, 0] * c + pts[:, 1] * s
        local_y = -pts[:, 0] * s + pts[:, 1] * c
        return np.stack([local_x, local_y], axis=1)

    def at_end(self, idx, margin):
        return (not self.closed) and idx >= len(self) - 1 - margin
