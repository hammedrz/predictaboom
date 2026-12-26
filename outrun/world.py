"""Game rules only: no drawing, no learning. Runs the same with a person or a bot.

A mine works like this:
  commit  the ghost secretly picks the spot where it thinks you will be in FUSE seconds.
          You hear a tick, so you know it has committed, but not where.
  blast   FUSE seconds later the mine goes off at that spot.
"""
import math
import random

import numpy as np

W, H = 1000, 700
MAX_SPEED = 650.0  # px/s: without a limit, teleporting would beat any predictor
ACCEL = 4000.0  # px/s^2: a full reversal takes about 0.3 s
PLAYER_R = 12

TICK = 1 / 60
FRAME_EVERY = 2  # record one frame every 2 ticks = 30 Hz
FPS = 30
FUSE = 0.7
FUSE_FRAMES = round(FUSE * FPS)
BLAST_R = 75
GAP = (0.6, 1.4)  # random pause between a blast and the next commit
WARMUP = 2.0  # no mines at the start of a round

N_COINS = 3
COIN_TTL = 5.0
COIN_R = 26

HEALTH = 100.0
# Tuned with bots so that dodging well beats both ignoring the ghost and ignoring the coins.
COIN_HEAL = 1.5
DRAIN = 1.5  # health/s at the start: standing around doing nothing loses
DRAIN_GROWTH = 0.03  # extra health/s for every second survived, so rounds end
DAMAGE = 18.0

# Columns of a recorded frame.
T, X, Y, VX, VY, COINS, FUSE_LEFT, SINCE_COIN = 0, 1, 2, 3, 4, 5, 14, 15
ROW = 16


def clamp(x, y):
    return min(max(x, 0.0), W), min(max(y, 0.0), H)


def straight_rule(row):
    """Dumb ghost 1: you keep going exactly as you are."""
    return clamp(row[X] + row[VX] * FUSE, row[Y] + row[VY] * FUSE)


def coin_rule(row):
    """Dumb ghost 2: you head for the nearest coin and stop there."""
    c = np.asarray(row[COINS:COINS + 3 * N_COINS]).reshape(N_COINS, 3)
    d = np.hypot(c[:, 0] - row[X], c[:, 1] - row[Y])
    i = int(d.argmin())
    f = min(1.0, 0.8 * MAX_SPEED * FUSE / max(d[i], 1.0))
    return clamp(row[X] + (c[i, 0] - row[X]) * f, row[Y] + (c[i, 1] - row[Y]) * f)


RULES = {"straight": straight_rule, "coin": coin_rule}


class World:
    def __init__(self, aim, seed=None):
        """aim(frames) -> (x, y): the ghost's guess of where you will be in FUSE seconds."""
        self.aim = aim
        self.rng = random.Random(seed)
        self.x, self.y, self.vx, self.vy = W / 2, H / 2, 0.0, 0.0
        self.ticks = 0
        self.health = HEALTH
        self.coins_taken = 0
        self.last_coin = 0.0
        self.coins = [self._new_coin(COIN_TTL * (0.5 + 0.25 * i)) for i in range(N_COINS)]
        self.mine = None
        self.next_commit = WARMUP
        self.frames = []
        self.blasts = []
        self.over = False

    @property
    def t(self):
        return self.ticks * TICK

    def _new_coin(self, ttl=COIN_TTL):
        while True:
            x, y = self.rng.uniform(50, W - 50), self.rng.uniform(50, H - 50)
            if math.hypot(x - self.x, y - self.y) > 180:
                return [x, y, ttl]

    def step(self, target):
        """Advance one tick towards target. Returns a list of (kind, data) events."""
        if self.over:
            return []
        events = []
        self.ticks += 1
        self._move(target)

        for i, c in enumerate(self.coins):
            c[2] -= TICK
            if math.hypot(c[0] - self.x, c[1] - self.y) < COIN_R + PLAYER_R:
                self.coins_taken += 1
                self.last_coin = self.t
                self.health = min(HEALTH, self.health + COIN_HEAL)
                events.append(("coin", (c[0], c[1])))
                self.coins[i] = self._new_coin()
            elif c[2] <= 0:
                self.coins[i] = self._new_coin()

        self.health -= (DRAIN + DRAIN_GROWTH * self.t) * TICK

        if self.ticks % FRAME_EVERY == 0:
            if self.mine and len(self.frames) >= self.mine["frame"] + FUSE_FRAMES:
                events.append(("blast", self._blast()))
            commit = self.mine is None and self.t >= self.next_commit
            self._record(commit)
            if commit:
                row = self.frames[-1]
                self.mine = {
                    "frame": len(self.frames) - 1,
                    "ghost": clamp(*self.aim(self.frames)),
                    **{name: rule(row) for name, rule in RULES.items()},
                }
                events.append(("commit", None))

        if self.health <= 0:
            self.health, self.over = 0.0, True
            events.append(("over", None))
        return events

    def _move(self, target):
        dx, dy = target[0] - self.x, target[1] - self.y
        d = math.hypot(dx, dy)
        speed = min(MAX_SPEED, d * 12)
        wx, wy = (dx / d * speed, dy / d * speed) if d > 1e-6 else (0.0, 0.0)
        ax, ay = wx - self.vx, wy - self.vy
        a = math.hypot(ax, ay)
        k = min(1.0, ACCEL * TICK / a) if a > 1e-6 else 0.0
        self.vx += ax * k
        self.vy += ay * k
        x, y = self.x + self.vx * TICK, self.y + self.vy * TICK
        self.x, self.y = clamp(x, y)
        if self.x != x:
            self.vx = 0.0
        if self.y != y:
            self.vy = 0.0

    def _record(self, commit):
        if commit:
            fuse = 1.0
        elif self.mine:
            fuse = 1.0 - (len(self.frames) - self.mine["frame"]) / FUSE_FRAMES
        else:
            fuse = 0.0
        self.frames.append([self.t, self.x, self.y, self.vx, self.vy,
                            *(v for c in self.coins for v in c), fuse, self.t - self.last_coin])

    def _blast(self):
        m, self.mine = self.mine, None
        hit = {k: math.hypot(m[k][0] - self.x, m[k][1] - self.y) < BLAST_R
               for k in ("ghost", *RULES)}
        obvious = any(hit[k] for k in RULES)
        if hit["ghost"]:
            self.health -= DAMAGE
        self.next_commit = self.t + self.rng.uniform(*GAP)
        b = {"t": self.t, "at": m, "you": (self.x, self.y), "hit": hit,
             "obvious": obvious}
        self.blasts.append(b)
        return b
