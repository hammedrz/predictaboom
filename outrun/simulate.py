"""Does the ghost really learn? Bots play while it trains, faster than real time.

Every guess is made before the truth is known, so the hit rates are honest.
    uv run python -m outrun.simulate habit --minutes 6
"""
import argparse
import time

import numpy as np
import torch

from . import world as w
from .bots import BOTS
from .ghost import Learner


def run(bot_name, minutes=6, seed=0, **learner_args):
    torch.set_num_threads(1)
    learner = Learner(seed=seed, **learner_args)
    total, blasts, rounds = 0.0, [], []
    while total < minutes * 60:
        world = w.World(learner.net.aim, seed=seed * 1000 + len(rounds))
        bot = BOTS[bot_name](seed * 1000 + len(rounds))
        learner.new_round()
        sent = 0
        while not world.over:
            world.step(bot.target(world))
            if len(world.frames) - sent >= 15:  # twice a second
                learner.add(world.frames[sent:])
                sent = len(world.frames)
                learner.train()
        blasts += [(total + b["t"], *(b["hit"][k] for k in ("ghost", *w.RULES)), b["obvious"]) for b in world.blasts]
        rounds.append((world.t, world.coins_taken))
        total += world.t
    return np.array(blasts, float), np.array(rounds, float), learner


def report(name, blasts, rounds, minutes):
    print(f"\n{name}: {len(rounds)} rounds, first {rounds[0, 0]:.0f}s, last {rounds[-1, 0]:.0f}s, "
          f"mean {rounds[:, 0].mean():.0f}s, {rounds[:, 1].sum() / rounds[:, 0].sum() * 60:.0f} coins/min")
    print("  minute  mines  ghost  straight  coin  | ghost hit, no rule did")
    for lo in range(0, int(minutes), 2):
        m = blasts[(blasts[:, 0] >= lo * 60) & (blasts[:, 0] < (lo + 2) * 60)]
        if len(m):
            read = (m[:, 1] * (1 - m[:, 4])).mean()
            print(f"  {lo}-{lo + 2:<5} {len(m):5}  {m[:, 1].mean():5.0%}  {m[:, 2].mean():8.0%}  {m[:, 3].mean():4.0%}  | {read:4.0%}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bot", choices=BOTS)
    p.add_argument("--minutes", type=float, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps-per-frame", type=float, default=0.25)
    a = p.parse_args()
    t = time.time()
    blasts, rounds, learner = run(a.bot, a.minutes, a.seed, steps_per_frame=a.steps_per_frame)
    report(a.bot, blasts, rounds, a.minutes)
    print(f"  {learner.steps} training steps, {time.time() - t:.0f}s wall time")


if __name__ == "__main__":
    main()
