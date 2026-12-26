"""Trains the ghost in a separate process, so learning never makes the game stutter."""
import multiprocessing as mp
import os
import queue
import signal
import time
from pathlib import Path

import numpy as np

from .speed import full_speed


def _save(weights, folder):
    tmp = folder / "ghost.tmp.npz"
    np.savez(tmp, **weights)
    os.replace(tmp, folder / "ghost.npz")


def _run(inbox, outbox, folder):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    full_speed()
    if hasattr(os, "nice"):  # not on Windows
        os.nice(5)
    import torch

    from .ghost import Learner, load_player
    torch.set_num_threads(1)
    learner = Learner()
    if folder:
        rounds = load_player(learner, folder)
        if rounds and not (folder / "ghost.npz").exists():
            learner.credit = 1000  # recordings but no brain: rebuild it
    published_steps, published_at = -1, 0.0
    while True:
        try:
            # Sleep when there is nothing to learn from; otherwise just peek.
            kind, data = inbox.get(timeout=0.001 if learner.credit >= 1 and learner.valid else 0.2)
        except queue.Empty:
            if not mp.parent_process().is_alive():
                return  # the game was killed: do not live on without it
        else:
            if kind == "frames":
                learner.add(data)
            elif kind == "round":
                learner.new_round()
                if folder:
                    _save(learner.weights(), folder)
            elif kind == "stop":
                if folder:
                    _save(learner.weights(), folder)
                return
            if not inbox.empty():
                continue
        learner.train(max_steps=5)
        if learner.steps != published_steps and time.time() - published_at > 1:
            try:
                outbox.put_nowait((learner.steps, learner.weights()))
                published_steps, published_at = learner.steps, time.time()
            except queue.Full:
                pass


class Trainer:
    def __init__(self, folder: Path | None):
        ctx = mp.get_context("spawn")
        self.inbox, self.outbox = ctx.Queue(), ctx.Queue(maxsize=1)
        self.process = ctx.Process(target=_run, args=(self.inbox, self.outbox, folder), daemon=True)
        self.process.start()

    def send(self, frames):
        self.inbox.put(("frames", np.array(frames, np.float32)))

    def end_round(self):
        self.inbox.put(("round", None))

    def latest(self):
        """(steps, weights) if a newer brain is ready, else None."""
        try:
            return self.outbox.get_nowait()
        except queue.Empty:
            return None

    def close(self):
        self.inbox.put(("stop", None))
        end = time.time() + 5
        while self.process.is_alive() and time.time() < end:
            self.latest()  # an unread message would stop the process from exiting
            self.process.join(0.05)
        if self.process.is_alive():
            self.process.terminate()
