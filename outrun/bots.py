"""Simulated players, for testing the game without a person."""
import math
import random

from . import world as w


class Bot:
    def __init__(self, seed=0):
        self.rng = random.Random(seed)
        self.seen_coins = 0
        self.loop_until = -1.0
        self.dodge = None
        self.was_armed = False

    def noise(self, world, x, y, s=12):
        return x + self.rng.gauss(0, s), y + self.rng.gauss(0, s)

    def nearest(self, world):
        return min(world.coins, key=lambda c: math.hypot(c[0] - world.x, c[1] - world.y))


class Straight(Bot):
    """Runs at the nearest coin and never dodges."""

    def target(self, world):
        c = self.nearest(world)
        return self.noise(world, c[0], c[1])


class Habit(Bot):
    """Has habits it does not know about: loops left after a coin, usually dodges left."""

    dodge_left = 0.85

    def target(self, world):
        t = world.t
        if world.coins_taken != self.seen_coins:
            self.seen_coins = world.coins_taken
            self.loop_until = t + 0.45
        armed = world.mine is not None
        if armed and not self.was_armed:
            side = -1 if self.rng.random() < self.dodge_left else 1
            self.dodge = (t + self.rng.gauss(0.22, 0.04), t + 0.7, side)
        self.was_armed = armed
        side = None
        if self.dodge and self.dodge[0] <= t < self.dodge[1]:
            side = self.dodge[2]
        elif t < self.loop_until:
            side = -1
        if side is not None and math.hypot(world.vx, world.vy) > 60:
            a = math.atan2(world.vy, world.vx) + side * 0.9
            return self.noise(world, world.x + math.cos(a) * 200, world.y + math.sin(a) * 200)
        c = self.nearest(world)
        return self.noise(world, c[0], c[1])


class CoinFlip(Habit):
    """Same player, but dodges left or right at random: a harder read."""

    dodge_left = 0.5


class Surprise(Bot):
    """Runs for coins, but after half the warning ticks swerves in a random direction or brakes."""

    until, angle = 0.0, None

    def target(self, world):
        armed = world.mine is not None
        if armed and not self.was_armed and self.rng.random() < 0.5:
            self.dodge = world.t + self.rng.gauss(0.22, 0.04)
            self.angle = self.rng.choice((None, self.rng.uniform(0, 2 * math.pi)))
        self.was_armed = armed
        if self.dodge and self.dodge <= world.t < self.dodge + 0.35:
            if self.angle is None:
                return world.x, world.y
            return world.x + math.cos(self.angle) * 200, world.y + math.sin(self.angle) * 200
        c = self.nearest(world)
        return self.noise(world, c[0], c[1])


class Jitter(Bot):
    """Tries to cheat by shaking on the spot."""

    def target(self, world):
        return world.x + self.rng.uniform(-300, 300), world.y + self.rng.uniform(-300, 300)


class Wander(Bot):
    """Runs to random places and ignores coins."""

    goal, until = (w.W / 2, w.H / 2), 0.0

    def target(self, world):
        if world.t >= self.until:
            self.goal = self.rng.uniform(0, w.W), self.rng.uniform(0, w.H)
            self.until = world.t + self.rng.uniform(0.2, 0.7)
        return self.goal


BOTS = {b.__name__.lower(): b for b in (Straight, Habit, CoinFlip, Surprise, Jitter, Wander)}
