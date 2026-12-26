"""The playable game: window, sound, saving. Rules are in world.py, learning in ghost.py."""
import argparse
import importlib.util
import json
import re
import sys
import time

import numpy as np
import pygame
import torch

from . import world as w
from .bots import BOTS
from .ghost import Ghost, load_weights
from .hand import HandInput
from .paths import HOME, INSTALLED
from .trainer import Trainer
from .view import View

DATA = HOME / "data"
SEND_EVERY = 15  # frames, so the trainer hears from the game twice a second
HAND_BACK = 0.6  # seconds your hand must be visible before a paused round goes on
VERDICT_MINES = 40  # fewer than this and a gap between hit rates is mostly luck


def rate(blasts, key):
    return sum(b["hit"][key] for b in blasts) / len(blasts) if blasts else 0.0


def best_rule(blasts):
    return max(rate(blasts, k) for k in w.RULES)


class Sounds:
    def __init__(self):
        self.s = {}
        try:
            pygame.mixer.init(44100, -16, 2, 256)
        except pygame.error:
            return  # no audio device: play silently
        self.s = {"commit": self._tone(880, 880, 0.05, 0.35), "coin": self._tone(1100, 1500, 0.07, 0.15),
                  "miss": self._tone(200, 120, 0.15, 0.2), "hit": self._tone(160, 40, 0.4, 0.6, noise=0.5)}

    @staticmethod
    def _tone(f0, f1, dur, vol, noise=0.0):
        rate_, _, channels = pygame.mixer.get_init()
        n = int(rate_ * dur)
        wave = np.sin(2 * np.pi * np.cumsum(np.linspace(f0, f1, n)) / rate_)
        wave = (1 - noise) * wave + noise * np.random.default_rng(0).uniform(-1, 1, n)
        a = (wave * np.linspace(1, 0, n) ** 2 * vol * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(np.ascontiguousarray(np.repeat(a[:, None], channels, 1)))

    def play(self, name):
        if name in self.s:
            self.s[name].play()


class Game:
    def __init__(self, player="me", bot=None, webcam=False, camera=None):
        torch.set_num_threads(1)
        self.player, self.bot_name = player, bot
        # Bot rounds are never saved. A hand moves differently from a mouse, so it gets its own ghost.
        self.folder = None if bot else DATA / (player + "-webcam" if webcam else player)
        self.history = []
        if self.folder:
            self.folder.mkdir(parents=True, exist_ok=True)
            log = self.folder / "history.jsonl"
            if log.exists():
                self.history = [json.loads(line) for line in log.read_text().splitlines() if line]

        self.net = Ghost()
        self.steps = 0
        self.trainer = Trainer(self.folder)
        self.hand = HandInput(camera) if webcam else None
        self.hand_since = None  # when the hand came back into view
        self.waiting = False  # paused because the hand left the picture
        self.mode = "title"
        self.world = None
        self.mines = []  # every blast this session
        self.xray = False
        self.running = True
        self.aim_point = (w.W / 2, w.H / 2)  # where the mouse or finger points
        self.view = View(self)
        self.sounds = Sounds()

    # ---- rounds ----

    def start_round(self):
        self.world = w.World(self.net.aim)
        self.bot = BOTS[self.bot_name](int(time.time())) if self.bot_name else None
        self.world.pickups = []
        self.sent, self.peeked, self.cloud, self.lag = 0, self.xray, None, 0.0
        self.mode = "play"
        pygame.mouse.set_visible(False)

    def finish_round(self, completed):
        world = self.world
        self.trainer.send(world.frames[self.sent:])
        self.trainer.end_round()
        pygame.mouse.set_visible(True)
        entry = {"seconds": round(world.t, 1), "coins": world.coins_taken, "mines": len(world.blasts),
                 "ghost": rate(world.blasts, "ghost"), "rule": best_rule(world.blasts), "peeked": self.peeked}
        if self.folder and world.t > 5:
            np.savez_compressed(self.folder / f"round-{time.strftime('%Y%m%d-%H%M%S')}.npz",
                                frames=np.array(world.frames, np.float32))
        if completed:
            self.history.append(entry)
            if self.folder:
                with open(self.folder / "history.jsonl", "a") as f:
                    f.write(json.dumps(entry) + "\n")
        self.mode = "over" if completed else "title"

    # ---- input and time ----

    def key(self, k):
        if k == pygame.K_ESCAPE:
            if self.mode in ("play", "pause"):
                self.finish_round(completed=False)
            else:
                self.running = False
        elif k == pygame.K_SPACE:
            if self.mode == "pause":
                self.mode = "play"
                pygame.mouse.set_visible(False)
            elif self.mode != "play" and (not self.hand or self.hand.visible):
                self.start_round()
        elif k == pygame.K_p and self.mode == "play":
            self.pause()
        elif k == pygame.K_f:
            pygame.display.toggle_fullscreen()
        elif k == pygame.K_m and self.hand:
            self.hand.flip()
        elif k == pygame.K_g:
            self.xray = not self.xray
            if self.xray and self.mode in ("play", "pause"):
                self.peeked = True

    def pause(self, waiting=False):
        self.mode, self.waiting = "pause", waiting
        pygame.mouse.set_visible(True)

    def update(self, dt, mouse):
        new = self.trainer.latest()
        if new:
            self.steps = new[0]
            load_weights(self.net, new[1])
        if self.hand:
            self.watch_hand()
        if self.mode != "play":
            return
        self.lag = min(self.lag + dt, 0.1)
        while self.lag >= w.TICK and self.mode == "play":
            self.lag -= w.TICK
            world = self.world
            self.aim_point = self.hand.point if self.hand else mouse
            target = self.bot.target(world) if self.bot else self.aim_point
            for kind, data in world.step(target):
                self.on_event(kind, data)
        world = self.world
        if self.mode == "play" and len(world.frames) - self.sent >= SEND_EVERY:
            self.trainer.send(world.frames[self.sent:])
            self.sent = len(world.frames)
        if self.xray and len(world.frames) >= 30:
            self.cloud = self.net.cloud(world.frames, 80)

    def watch_hand(self):
        """Losing the hand pauses the round; showing it again continues it."""
        if not self.hand.visible:
            self.hand_since = None
            if self.mode == "play":
                self.pause(waiting=True)
        elif self.hand_since is None:
            self.hand_since = time.time()
        elif self.mode == "pause" and self.waiting and time.time() - self.hand_since > HAND_BACK:
            self.mode, self.lag = "play", 0.0
            pygame.mouse.set_visible(False)

    def on_event(self, kind, data):
        if kind == "blast":
            self.mines.append(data)
            self.sounds.play("hit" if data["hit"]["ghost"] else "miss")
        elif kind == "coin":
            self.world.pickups.append((self.world.t, data))
            self.sounds.play("coin")
        elif kind == "commit":
            self.sounds.play("commit")
        elif kind == "over":
            self.finish_round(completed=True)

    # ---- numbers for the screen ----

    @staticmethod
    def rate(mines, key):
        return best_rule(mines) if key == "rule" else rate(mines, key)

    def verdict(self):
        """Judge the ghost over the latest scored rounds, pooled until there are enough mines."""
        n = ghost = rule = 0
        for h in reversed(self.history):
            if h["peeked"]:
                continue
            n, ghost, rule = n + h["mines"], ghost + h["mines"] * h["ghost"], rule + h["mines"] * h["rule"]
            if n >= VERDICT_MINES:
                gap = (ghost - rule) / n
                start = f"Over your last {n} mines, "
                if gap > 0.15:
                    return start + "it is reading your habits."
                if gap > -0.05:
                    return start + "it is no better than a simple rule."
                return start + "a simple rule beats it. You are hard to read."
        return f"{VERDICT_MINES - n} more mines before we can say whether it knows you."

    # ---- main loop ----

    def loop(self):
        clock = pygame.time.Clock()
        try:
            while self.running:
                dt = clock.tick(60) / 1000
                for e in pygame.event.get():
                    if e.type == pygame.QUIT:
                        if self.mode in ("play", "pause"):
                            self.finish_round(completed=False)
                        self.running = False
                    elif e.type == pygame.KEYDOWN:
                        self.key(e.key)
                    elif e.type == pygame.WINDOWFOCUSLOST and self.mode == "play" and not self.bot:
                        self.pause()
                self.update(dt, self.view.to_world(pygame.mouse.get_pos()))
                self.view.draw()
        except KeyboardInterrupt:
            pass
        finally:
            pygame.quit()  # the window goes at once; the helpers may need a second to finish
            self.trainer.close()
            if self.hand:
                self.hand.close()


def check(seconds=60):
    """Prove that a build works: a bot plays until the training process sends back a trained network."""
    DATA.mkdir(parents=True, exist_ok=True)
    game, end, clock = Game(bot="habit"), time.time() + seconds, pygame.time.Clock()
    while not game.steps and time.time() < end:
        if game.mode != "play":
            game.start_round()
        pygame.event.pump()
        game.update(clock.tick(60) / 1000, (0, 0))
        game.view.draw()
    pygame.quit()
    game.trainer.close()
    return 0 if game.steps else 1


def main():
    p = argparse.ArgumentParser(description="A dodge game against a network that learns your habits.")
    p.add_argument("--player", default="me", help="whose ghost to face and train (default: me)")
    p.add_argument("--bot", choices=BOTS, help="watch a bot play instead; nothing is saved")
    p.add_argument("--webcam", action="store_true", help="steer with your index finger (has its own ghost)")
    p.add_argument("--camera", type=int, metavar="N", help="use camera number N instead of the first one")
    p.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.check:
        sys.exit(check())
    if a.bot and a.webcam:
        p.error("choose --bot or --webcam, not both")
    if a.webcam and importlib.util.find_spec("mediapipe") is None:
        p.error("the installed game has no hand tracker. Run it from source to use --webcam" if INSTALLED else
                "the hand tracker is not installed. Run: uv sync --extra webcam")
    if not re.fullmatch(r"[\w-]+", a.player):
        p.error("--player may only use letters, digits, - and _")
    Game(a.player, a.bot, a.webcam, a.camera).loop()


if __name__ == "__main__":
    main()
