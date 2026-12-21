"""
car_profiles.py - Different car characters for the racing agents.

Each car can get its own character: car model, top speed, engine power, tyre grip and mass.
The shared policy is told its own car's character (4 extra observation values), so one
network can learn to drive a fast-but-slippery car differently from a slow, grippy one.

    characters="fixed"   car i always gets PROFILES[i]          (evaluation: a fixed field)
    characters="random"  new random values every episode         (training: generalise)
    characters="off"     all cars identical (the original setup)

How the character is applied in CARLA:
    top speed   throttle limiter (throttle is cut near the top speed)
    power       engine torque curve scaled
    grip        tyre friction of every wheel scaled
    mass        vehicle mass scaled
"""
from dataclasses import dataclass, replace

try:
    import carla
except ImportError:  # unit tests without CARLA
    carla = None

CHAR_FEATURES = 4      # observation values: top_speed/30, power, grip, mass


@dataclass
class CarProfile:
    name: str
    blueprint: str
    top_speed: float   # m/s
    power: float       # engine torque factor
    grip: float        # tyre friction factor
    mass: float        # mass factor

    def features(self):
        return [self.top_speed / 30.0, self.power, self.grip, self.mass]

    def describe(self):
        return (f"{self.name} ({self.blueprint.split('.', 1)[-1]}, top {self.top_speed * 3.6:.0f} km/h, "
                f"power x{self.power:.2f}, grip x{self.grip:.2f}, mass x{self.mass:.2f})")


# One character per grid slot (car 0 .. car 5); more cars reuse the list.
PROFILES = [
    CarProfile("Rocket",   "vehicle.dodge.charger_2020",  top_speed=36.0, power=1.25, grip=0.85, mass=1.00),
    CarProfile("Grip",     "vehicle.mini.cooper_s_2021",  top_speed=26.0, power=0.95, grip=1.20, mass=0.85),
    CarProfile("Balanced", "vehicle.tesla.model3",        top_speed=30.0, power=1.00, grip=1.00, mass=1.00),
    CarProfile("Heavy",    "vehicle.lincoln.mkz_2020",    top_speed=31.0, power=1.10, grip=1.00, mass=1.30),
    CarProfile("Sprinter", "vehicle.audi.tt",             top_speed=28.0, power=1.20, grip=1.05, mass=0.90),
    CarProfile("Cruiser",  "vehicle.mercedes.coupe_2020", top_speed=33.0, power=0.90, grip=0.95, mass=1.10),
]

RANDOM_RANGES = dict(top_speed=(22.0, 37.0), power=(0.8, 1.3), grip=(0.8, 1.25), mass=(0.85, 1.35))


def profile_for(cid):
    return PROFILES[cid % len(PROFILES)]


def random_profile(rng, cid):
    """Same car model as the slot's profile, random physics."""
    vals = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in RANDOM_RANGES.items()}
    return replace(profile_for(cid), name="Random", **vals)


def base_physics(vehicle):
    """Unchanged physics of a freshly spawned car (the character is applied on top of it)."""
    return vehicle.get_physics_control()


def apply_physics(vehicle, base, profile):
    """Scale torque, tyre friction and mass of `vehicle` from its base physics."""
    pc = vehicle.get_physics_control()
    pc.torque_curve = [carla.Vector2D(x=p.x, y=p.y * profile.power) for p in base.torque_curve]
    pc.mass = base.mass * profile.mass
    wheels = pc.wheels
    for w, bw in zip(wheels, base.wheels):
        w.tire_friction = bw.tire_friction * profile.grip
    pc.wheels = wheels
    vehicle.apply_physics_control(pc)


def limit_throttle(throttle, speed, profile):
    """Throttle limiter: full throttle up to 3 m/s below the top speed, none above it."""
    return min(throttle, max(0.0, min(1.0, (profile.top_speed - speed) / 3.0)))
