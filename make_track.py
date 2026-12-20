"""Generate a closed race-track centreline from a few hand-placed control points.

The control points trace a twisty circuit layout on a 1500 x 1500 px sketch
(x to the right, y down). They are converted to metres, smoothed with a
closed Catmull-Rom spline, resampled every SPACING metres and written to CSV.

The same CSV is used by:
  * Unreal: ATrackGenerator (CenterlineCsv) builds road + walls from it
  * Python: track.py for the RL environment (centreline, progress, laps)

Run:  python make_track.py            -> tracks/circuit_centerline.csv + .png
Edit CONTROL_PX to change the layout, then run again.
"""
from pathlib import Path
import csv
import math

import numpy as np

# ---- layout (pixel coordinates on the sketch, clockwise) -------------------
CONTROL_PX = [
    (520, 1150), (800, 1150), (1120, 1150), (1270, 1095), (1335, 960),
    (1320, 810), (1210, 660), (1060, 460), (910, 260), (790, 150),
    (630, 130), (430, 190), (240, 340), (165, 470), (185, 600),
    (290, 675), (420, 625), (515, 480), (615, 385), (725, 395),
    (850, 515), (975, 645), (1055, 790), (1040, 915), (935, 975),
    (765, 965), (660, 890), (665, 790), (735, 715), (700, 630),
    (590, 640), (445, 750), (305, 880), (225, 1000), (240, 1105),
    (335, 1150),
]
METRES_PER_PX = 0.5        # 1500 px sketch -> 750 m square
SPACING = 2.0              # centreline sample spacing in metres
ROAD_WIDTH = 12.0          # used only for the preview / clearance check

OUT_DIR = Path(__file__).resolve().parent / "tracks"
NAME = "circuit"


def to_metres(points_px):
    pts = np.array(points_px, dtype=float) * METRES_PER_PX
    pts[:, 1] *= -1.0                      # sketch y is down, world y is up
    pts -= pts.mean(axis=0)                # centre the track on the origin
    return pts


def catmull_rom_closed(p, samples_per_seg=60):
    n = len(p)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = p[i - 1], p[i], p[(i + 1) % n], p[(i + 2) % n]
        for t in np.linspace(0.0, 1.0, samples_per_seg, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t
                              + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


def resample(poly, spacing):
    closed = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    n = int(round(total / spacing))
    targets = np.linspace(0.0, total, n, endpoint=False)
    x = np.interp(targets, s, closed[:, 0])
    y = np.interp(targets, s, closed[:, 1])
    return np.stack([x, y], axis=1), total


def curvature_radius(pts):
    prev, nxt = np.roll(pts, 1, axis=0), np.roll(pts, -1, axis=0)
    a = np.linalg.norm(pts - prev, axis=1)
    b = np.linalg.norm(nxt - pts, axis=1)
    c = np.linalg.norm(nxt - prev, axis=1)
    cross = np.abs((pts[:, 0] - prev[:, 0]) * (nxt[:, 1] - prev[:, 1])
                   - (pts[:, 1] - prev[:, 1]) * (nxt[:, 0] - prev[:, 0]))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a * b * c / (2.0 * cross)
    return np.where(np.isfinite(r), r, np.inf)


def min_clearance(pts, skip_m=60.0, spacing=SPACING):
    """Smallest distance between two parts of the track that are not neighbours."""
    n = len(pts)
    skip = int(skip_m / spacing)
    best = (np.inf, 0, 0)
    for i in range(n):
        d = np.linalg.norm(pts - pts[i], axis=1)
        idx = np.arange(n)
        gap = np.minimum(np.abs(idx - i), n - np.abs(idx - i))
        d[gap < skip] = np.inf
        j = int(np.argmin(d))
        if d[j] < best[0]:
            best = (d[j], i, j)
    return best


def main():
    ctrl = to_metres(CONTROL_PX)
    dense = catmull_rom_closed(ctrl)
    pts, length = resample(dense, SPACING)

    radius = curvature_radius(pts)
    clear, ci, cj = min_clearance(pts)

    OUT_DIR.mkdir(exist_ok=True)
    csv_path = OUT_DIR / f"{NAME}_centerline.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_m", "y_m"])
        for x, y in pts:
            w.writerow([f"{x:.3f}", f"{y:.3f}"])

    print(f"points        : {len(pts)} (every {SPACING} m)")
    print(f"lap length    : {length:.1f} m")
    print(f"tightest bend : radius {radius.min():.1f} m")
    print(f"min clearance : {clear:.1f} m between parallel sections "
          f"(needs > road width + walls = {ROAD_WIDTH + 2:.0f} m)")
    print(f"written       : {csv_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 8))
        loop = np.vstack([pts, pts[:1]])
        ax.plot(loop[:, 0], loop[:, 1], color="#555", lw=ROAD_WIDTH * 0.55,
                solid_capstyle="round", zorder=1)
        ax.plot(loop[:, 0], loop[:, 1], color="white", lw=0.8, ls="--", zorder=2)
        ax.scatter(ctrl[:, 0], ctrl[:, 1], s=14, color="#d33", zorder=3,
                   label="control points")
        ax.plot(*pts[0], marker="s", color="black", ms=8, zorder=4,
                label="start / finish")
        ax.annotate("", xy=pts[5], xytext=pts[0],
                    arrowprops=dict(arrowstyle="->", lw=2, color="black"))
        ax.plot([pts[ci, 0], pts[cj, 0]], [pts[ci, 1], pts[cj, 1]],
                color="orange", lw=1.5, label=f"min clearance {clear:.0f} m")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(f"{NAME}: {length:.0f} m lap, tightest bend r={radius.min():.0f} m")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        png = OUT_DIR / f"{NAME}_preview.png"
        fig.savefig(png, dpi=110)
        print(f"preview       : {png}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
