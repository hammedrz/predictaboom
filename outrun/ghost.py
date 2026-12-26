"""The ghost: a small recurrent network that predicts where you are about to be.

Written in plain NumPy, because PyTorch would make the download several times larger. The gradients
are worked out by hand; tests/test_torch.py checks them, and the training, against PyTorch.
"""
import math
from pathlib import Path

import numpy as np

from . import world as w

HISTORY = 30  # 1 second of frames
LOOKBACK = np.arange(-HISTORY + 2, 1, 2)  # every other one: neighbours are near-identical
HORIZONS = (w.FUSE_FRAMES // 2, w.FUSE_FRAMES)  # the mine uses the last one
MIXTURES = 5  # lets the ghost believe "left OR right" instead of averaging them
SCALE = 300.0  # px per unit of predicted displacement
N_FEAT = 15
RECENT = 120 * w.FPS  # "the last two minutes"


def features(rows):
    """Raw frames (n, ROW) -> network inputs (n, N_FEAT). The mouse cursor is
    deliberately absent: it would show where you intend to go, which is cheating."""
    r = np.asarray(rows, dtype=np.float32).reshape(-1, w.ROW)
    c = r[:, w.COINS:w.COINS + 3 * w.N_COINS].reshape(-1, w.N_COINS, 3).copy()
    c[:, :, 0] -= r[:, None, w.X]
    c[:, :, 1] -= r[:, None, w.Y]
    order = np.hypot(c[:, :, 0], c[:, :, 1]).argsort(1)
    c = np.take_along_axis(c, order[:, :, None], 1) / np.array([SCALE, SCALE, w.COIN_TTL], np.float32)
    return np.concatenate([
        r[:, [w.X]] / w.W * 2 - 1, r[:, [w.Y]] / w.H * 2 - 1,
        r[:, [w.VX, w.VY]] / w.MAX_SPEED,
        c.reshape(len(r), -1),
        r[:, [w.FUSE_LEFT]],
        np.minimum(r[:, [w.SINCE_COIN]], 2) / 2,
    ], 1).astype(np.float32)


def sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)  # unlike 1 / (1 + exp(-x)), this cannot overflow


def log_softmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


class Ghost:
    """A GRU that reads the last second, then two layers that turn its final state into guesses."""

    def __init__(self, hidden=128, rng=None):
        self.rng = rng or np.random.default_rng()
        out = len(HORIZONS) * MIXTURES * 5
        # name: (shape, inputs per unit). Names, shapes and starting values are those of PyTorch.
        layout = {"gru.weight_ih_l0": ((3 * hidden, N_FEAT), hidden), "gru.weight_hh_l0": ((3 * hidden, hidden), hidden),
                  "gru.bias_ih_l0": ((3 * hidden,), hidden), "gru.bias_hh_l0": ((3 * hidden,), hidden),
                  "head.0.weight": ((hidden, hidden), hidden), "head.0.bias": ((hidden,), hidden),
                  "head.2.weight": ((out, hidden), hidden), "head.2.bias": ((out,), hidden)}
        self.hidden = hidden
        self.flat = np.zeros(sum(math.prod(shape) for shape, _ in layout.values()), np.float32)
        self.grad = np.zeros_like(self.flat)
        self.p, self.g, at = {}, {}, 0  # the same numbers by name: windows into flat and grad
        for name, (shape, fan) in layout.items():
            end = at + math.prod(shape)
            self.p[name], self.g[name] = self.flat[at:end].reshape(shape), self.grad[at:end].reshape(shape)
            self.p[name][...] = self.rng.uniform(-1, 1, shape) / math.sqrt(fan)
            at = end

    def forward(self, x):
        """Inputs (batch, time, features) -> log weights, means and log sigmas of the guesses."""
        p, n = self.p, self.hidden
        from_x = x @ p["gru.weight_ih_l0"].T + p["gru.bias_ih_l0"]
        h = np.zeros((len(x), n), np.float32)
        self.steps = []  # what backward() needs
        for t in range(x.shape[1]):
            from_h = h @ p["gru.weight_hh_l0"].T + p["gru.bias_hh_l0"]
            gates = sigmoid(from_x[:, t, :2 * n] + from_h[:, :2 * n])
            reset, keep, memory = gates[:, :n], gates[:, n:], from_h[:, 2 * n:]
            new = np.tanh(from_x[:, t, 2 * n:] + reset * memory)
            self.steps.append((h, reset, keep, memory, new))
            h = (1 - keep) * new + keep * h
        middle = np.maximum(h @ p["head.0.weight"].T + p["head.0.bias"], 0)
        o = (middle @ p["head.2.weight"].T + p["head.2.bias"]).reshape(-1, len(HORIZONS), MIXTURES, 5)
        self.x, self.h, self.middle, self.raw_ls = x, h, middle, o[..., 3:5]
        return log_softmax(o[..., 0]), o[..., 1:3], np.clip(o[..., 3:5], -4, 1.5)

    def loss(self, x, y):
        """How badly the guesses explain what happened. Leaves the gradient in self.grad."""
        logw, mu, ls = self.forward(x)
        inv = np.exp(-ls)
        z = (y[:, :, None] - mu) * inv
        joint = logw - 0.5 * (z ** 2).sum(-1) - ls.sum(-1) - math.log(2 * math.pi)
        top = joint.max(-1, keepdims=True)
        total = top + np.log(np.exp(joint - top).sum(-1, keepdims=True))
        blame = np.exp(joint - total)[..., None]  # how much each guess explains the truth
        o = np.concatenate([np.exp(logw)[..., None] - blame, -blame * z * inv,
                            blame * (1 - z ** 2) * ((self.raw_ls >= -4) & (self.raw_ls <= 1.5))], -1)
        self.backward(o.reshape(len(x), -1) / total.size)
        return -float(total.mean())

    def backward(self, d):
        p, g, n = self.p, self.g, self.hidden
        g["head.2.weight"][...], g["head.2.bias"][...] = d.T @ self.middle, d.sum(0)
        d = (d @ p["head.2.weight"]) * (self.middle > 0)
        g["head.0.weight"][...], g["head.0.bias"][...] = d.T @ self.h, d.sum(0)
        dh = d @ p["head.0.weight"]
        to_x = np.empty((len(self.steps), len(d), 3 * n), np.float32)
        to_h = np.empty_like(to_x)
        for t in range(len(self.steps) - 1, -1, -1):  # back through time
            h, reset, keep, memory, new = self.steps[t]
            dnew = dh * (1 - keep) * (1 - new ** 2)
            to_x[t, :, :n] = dnew * memory * reset * (1 - reset)
            to_x[t, :, n:2 * n] = dh * (h - new) * keep * (1 - keep)
            to_x[t, :, 2 * n:] = dnew
            to_h[t] = to_x[t]
            to_h[t, :, 2 * n:] *= reset
            dh = dh * keep + to_h[t] @ p["gru.weight_hh_l0"]
        to_x, to_h = to_x.reshape(-1, 3 * n), to_h.reshape(-1, 3 * n)
        g["gru.weight_ih_l0"][...] = to_x.T @ self.x.swapaxes(0, 1).reshape(-1, N_FEAT)
        g["gru.weight_hh_l0"][...] = to_h.T @ np.concatenate([s[0] for s in self.steps])
        g["gru.bias_ih_l0"][...], g["gru.bias_hh_l0"][...] = to_x.sum(0), to_h.sum(0)

    def cloud(self, frames, n=200):
        """Sampled future positions in px, shape (horizons, n, 2)."""
        rows = np.asarray(frames[-HISTORY:], np.float32)
        logw, mu, ls = (a[0] for a in self.forward(features(rows)[LOOKBACK - 1][None]))
        chance = np.exp(logw).cumsum(-1)
        k = (self.rng.random((len(HORIZONS), n, 1)) * chance[:, None, -1:] > chance[:, None]).sum(-1)[..., None]
        s = np.take_along_axis(mu, k, 1) + self.rng.normal(size=(len(HORIZONS), n, 2)) * np.exp(np.take_along_axis(ls, k, 1))
        p = s * SCALE + rows[-1, [w.X, w.Y]]
        return np.clip(p, 0, [w.W, w.H])

    def aim(self, frames):
        """The spot whose blast circle catches the most of the imagined futures."""
        p = self.cloud(frames)[-1]
        d2 = ((p[:, None] - p[None]) ** 2).sum(-1)
        inside = d2 < w.BLAST_R ** 2
        i = inside.sum(1).argmax()
        return tuple(float(v) for v in p[inside[i]].mean(0))


class AdamW:
    def __init__(self, net, lr, weight_decay=1e-3, clip=1.0):
        self.net, self.lr, self.weight_decay, self.clip = net, lr, weight_decay, clip
        self.m, self.v, self.t = np.zeros_like(net.flat), np.zeros_like(net.flat), 0

    def step(self):
        g = self.net.grad * min(1.0, self.clip / (float(np.linalg.norm(self.net.grad)) + 1e-6))
        self.t += 1
        self.m += 0.1 * (g - self.m)
        self.v += 0.001 * (g * g - self.v)
        size = np.sqrt(self.v / (1 - 0.999 ** self.t)) + 1e-8
        self.net.flat *= 1 - self.lr * self.weight_decay
        self.net.flat -= self.lr / (1 - 0.9 ** self.t) * self.m / size


class Learner:
    """Replay buffer plus optimiser. Labels are free: 0.7 s later, the truth arrives."""

    def __init__(self, seed=None, steps_per_frame=0.25, batch=64, lr=2e-3):
        self.rng = np.random.default_rng(seed)
        self.net = Ghost(rng=np.random.default_rng(seed))
        self.opt = AdamW(self.net, lr)
        self.steps_per_frame, self.batch = steps_per_frame, batch
        self.feat = np.zeros((4096, N_FEAT), np.float32)
        self.pos = np.zeros((4096, 2), np.float32)
        self.n = 0
        self.seg_start = 0
        self.valid = []  # frames with a full second behind them and a known future
        self.credit = 0.0
        self.steps = 0

    def new_round(self):
        self.seg_start = self.n

    def add(self, rows, credit=True):
        rows = np.asarray(rows, np.float32).reshape(-1, w.ROW)
        if not len(rows):
            return
        while self.n + len(rows) > len(self.feat):
            self.feat = np.concatenate([self.feat, np.zeros_like(self.feat)])
            self.pos = np.concatenate([self.pos, np.zeros_like(self.pos)])
        end = self.n + len(rows)
        self.feat[self.n:end] = features(rows)
        self.pos[self.n:end] = rows[:, [w.X, w.Y]]
        first = max(self.n - HORIZONS[-1], self.seg_start + HISTORY - 1)
        self.valid.extend(range(first, end - HORIZONS[-1]))
        self.n = end
        if credit:  # training is rationed by new data, so idling cannot cause overfitting
            self.credit = min(self.credit + len(rows) * self.steps_per_frame, 300)

    def step(self):
        """One gradient step, half on the last two minutes and half on everything."""
        v = np.asarray(self.valid[-RECENT:]) if self.steps % 2 == 0 else np.asarray(self.valid)
        i = self.rng.choice(v, self.batch)
        x = self.feat[i[:, None] + LOOKBACK]
        y = (self.pos[i[:, None] + np.array(HORIZONS)] - self.pos[i][:, None]) / SCALE
        loss = self.net.loss(x, y)
        self.opt.step()
        self.steps += 1
        return loss

    def train(self, max_steps=10**9):
        done = 0
        while self.credit >= 1 and done < max_steps and len(self.valid) >= self.batch:
            self.step()
            self.credit -= 1
            done += 1
        return done

    def weights(self):
        return {k: v.copy() for k, v in self.net.p.items()}


def load_weights(net, weights):
    for name, window in net.p.items():
        window[...] = weights[name]


def load_player(learner, folder: Path):
    """Give a new session yesterday's memory. Returns the number of rounds loaded."""
    rounds = sorted(folder.glob("round-*.npz"))
    for f in rounds:
        learner.new_round()
        learner.add(np.load(f)["frames"], credit=False)
    learner.new_round()
    saved = folder / "ghost.npz"
    if saved.exists():
        with np.load(saved) as z:
            load_weights(learner.net, dict(z))
    return len(rounds)
