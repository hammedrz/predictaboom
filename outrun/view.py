"""Everything you see. Three colours carry meaning: white is you, red is the ghost, gold is coins.

All positions are in design units; the window is drawn at the screen's real resolution, so
nothing is stretched. Shapes are made once as smooth-edged sprites and reused.
"""
import math
import os
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pygame

from . import world as w
from .hand import BOX, FAILED, PREVIEW_H, PREVIEW_W, READY

FONTS = Path(__file__).resolve().parent / "fonts"
MARGIN, TOP = 24, 88  # around the arena
WIDTH, HEIGHT = w.W + 2 * MARGIN, w.H + TOP + MARGIN

BG, ARENA, FAINT = (10, 11, 13), (19, 20, 23), (44, 46, 52)
INK, DIM = (243, 241, 236), (142, 143, 150)
GHOST, COIN = (255, 90, 60), (232, 196, 104)

DISPLAY, BOLD, TEXT = "display-bold.ttf", "text-bold.ttf", "text-medium.ttf"
RECENT_MINES = 30
CHART_ROUNDS = 20


def ease(x):
    return 1 - (1 - min(max(x, 0.0), 1.0)) ** 3


def curve(a, b, c, d, t):
    """A point between b and c on a smooth line through a, b, c and d (Catmull-Rom)."""
    return tuple(q + t * (r - p + t * (2 * p - 5 * q + 4 * r - s + t * (3 * (q - r) + s - p))) / 2
                 for p, q, r, s in zip(a, b, c, d))


def percent(x):
    return f"{x:.0%}"


# ---- smooth sprites, in real pixels ----

def _sprite(alpha, color):
    s = pygame.Surface(alpha.shape, pygame.SRCALPHA)
    s.fill((*color, 0))
    pygame.surfarray.pixels_alpha(s)[:] = (np.clip(alpha, 0, 1) * 255).astype(np.uint8)
    return s


def _grid(size):
    c = np.arange(size) - (size - 1) / 2
    return c[:, None], c[None, :]


@lru_cache(4096)
def disc(r, color, line=0, part=1.0):
    """A disc, or a ring when line > 0. part < 1 draws only that share of the ring, from the top."""
    x, y = _grid(2 * r + 4)
    d = np.hypot(x, y)
    a = np.clip(r - d + 0.5, 0, 1)
    if line:
        a = a * np.clip(d - (r - line) + 0.5, 0, 1)
    if part < 1:
        turn = (np.arctan2(x, -y) / (2 * np.pi)) % 1
        a = a * np.clip((part - turn) * 2 * np.pi * r + 0.5, 0, 1)
    return _sprite(a, color)


@lru_cache(16)
def glow(r, color):
    x, y = _grid(2 * r)
    return _sprite(np.clip(1 - np.hypot(x, y) / r, 0, 1) ** 2.2, color)


@lru_cache(64)
def panel(width, height, r, color, line=0):
    x = np.abs(np.arange(width) - (width - 1) / 2)[:, None] - (width / 2 - r)
    y = np.abs(np.arange(height) - (height - 1) / 2)[None, :] - (height / 2 - r)
    d = np.hypot(np.maximum(x, 0), np.maximum(y, 0)) + np.minimum(np.maximum(x, y), 0) - r
    a = np.clip(0.5 - d, 0, 1)
    if line:
        a = a * np.clip(d + line + 0.5, 0, 1)
    return _sprite(a, color)


class View:
    def __init__(self, game):
        self.g = game
        os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")  # real pixels on Windows
        pygame.init()
        pygame.display.set_caption("Predictaboom")
        dw, dh = pygame.display.get_desktop_sizes()[0]
        self.k = min(max(min(dw * 0.94 / WIDTH, dh * 0.88 / HEIGHT), 0.6), 2.0)
        pygame.display.set_icon(self._icon())
        self.screen = pygame.display.set_mode((self.px(WIDTH), self.px(HEIGHT)), pygame.SCALED | pygame.RESIZABLE)
        self.fonts, self.texts = {}, {}
        self.plain, self.back = self._background(dots=False), self._background()
        self.fog = None  # behind menus: how visible the game is, as a function of x
        for r in range(0, w.BLAST_R + 2, 2):  # make the big shapes now, not in the middle of a round
            disc(max(1, self.px(r)), GHOST)
            disc(max(1, self.px(r)), GHOST, self.k * 1.5)
        self.edge = panel(self.px(w.W), self.px(w.H), self.px(22), GHOST, self.k * 1.5)
        self.mode, self.since = None, 0.0
        self.health, self.t = w.HEALTH, time.time()
        self.shift = (0, 0)
        self.demo = None

    def px(self, v):
        return round(v * self.k)

    def to_world(self, mouse):
        return mouse[0] / self.k - MARGIN, mouse[1] / self.k - TOP

    @staticmethod
    def _icon():
        s = pygame.Surface((64, 64), pygame.SRCALPHA)
        s.blit(disc(20, GHOST, 4), (20, 10))
        s.blit(disc(17, INK), (4, 17))
        return s

    def _background(self, dots=True):
        s = pygame.Surface(self.screen.get_size())
        s.fill(BG)
        s.blit(panel(self.px(w.W), self.px(w.H), self.px(22), ARENA), (self.px(MARGIN), self.px(TOP)))
        dot = disc(max(1, self.px(1.2)), FAINT)
        for x in range(50, w.W if dots else 0, 100):
            for y in range(50, w.H, 100):
                s.blit(dot, dot.get_rect(center=(self.px(x + MARGIN), self.px(y + TOP))))
        return s.convert()

    # ---- pieces ----

    def put(self, sprite, x, y, alpha=1.0):
        """Centre a sprite on a design position."""
        if self.fog:
            alpha *= self.fog(x)
        if alpha <= 0:
            return
        sprite.set_alpha(min(255, int(alpha * 255)))
        self.screen.blit(sprite, sprite.get_rect(center=(self.px(x), self.px(y))))

    def at(self, x, y):
        """Arena position -> design position."""
        return x + MARGIN + self.shift[0], y + TOP + self.shift[1]

    def disc(self, x, y, r, color, alpha=1.0, line=0, part=1.0):
        self.put(disc(max(1, self.px(r)), color, self.k * line, part), x, y, alpha)

    def panel(self, x, y, width, height, r, color, alpha=1.0, line=0):
        if width * self.k >= 1:
            p = panel(self.px(width), self.px(height), min(self.px(r), self.px(width) / 2), color, self.k * line)
            p.set_alpha(int(alpha * 255))
            self.screen.blit(p, (self.px(x), self.px(y)))

    def font(self, name, size):
        if (name, size) not in self.fonts:
            self.fonts[name, size] = pygame.font.Font(FONTS / name, self.px(size))
        return self.fonts[name, size]

    def text(self, s, x, y, size=18, color=INK, font=TEXT, align="left", alpha=1.0):
        """Draw text with its top at y. Returns its width in design units."""
        key = (s, size, color, font)
        if key not in self.texts:
            if len(self.texts) > 400:
                self.texts.clear()
            self.texts[key] = self.font(font, size).render(s, True, color)
        img = self.texts[key]
        width = img.get_width() / self.k
        img.set_alpha(int(alpha * 255))
        x -= {"left": 0, "center": width / 2, "right": width}[align]
        self.screen.blit(img, (self.px(x), self.px(y)))
        return width

    def paragraph(self, s, x, y, width, size=20, color=DIM, leading=1.5, alpha=1.0):
        font = self.font(TEXT, size)
        line = ""
        for word in s.split():
            if line and font.size(f"{line} {word}")[0] > width * self.k:
                self.text(line, x, y, size, color, alpha=alpha)
                line, y = "", y + size * leading
            line = f"{line} {word}".strip()
        self.text(line, x, y, size, color, alpha=alpha)
        return y + size * leading

    def keys(self, x, y, items, alpha=1.0):
        for key, what in items:
            width = self.text(key, x + 10, y + 5, 14, INK, BOLD, alpha=alpha) + 20
            self.panel(x, y, width, 28, 8, DIM, 0.55 * alpha, 1)
            x += width + 9
            x += self.text(what, x, y + 5, 14, DIM, alpha=alpha) + 26

    # ---- frame ----

    def draw(self):
        g, now = self.g, time.time()
        dt, self.t = min(now - self.t, 0.1), now
        if g.mode != self.mode:
            if g.mode == "play" and g.world and g.world.t < 0.1:
                self.health = w.HEALTH
            self.mode, self.since = g.mode, now
        enter = ease((now - self.since) / 0.45)
        slide = 14 * (1 - enter)

        if g.mode == "play":
            self.arena(g.world)
            self.hud(dt)
        elif g.mode == "title":
            # The demo fades out towards the text, and gives way to the camera picture.
            self.behind(None if g.hand else self._demo(dt), lambda x: 0.5 * ease((x - 560) / 260))
            self.title(now, enter, slide)
        elif g.mode == "pause":
            self.behind(None if g.hand else g.world, lambda x: 0.13 + 0.4 * ease((x - 420) / 260))
            self.pause(enter, slide)
        else:
            self.behind(None)
            self.over(enter, slide)
        pygame.display.flip()

    def behind(self, world, fog=None):
        """The game, faded back, as the background of a menu."""
        if world is None:
            self.screen.blit(self.plain, (0, 0))
            return
        self.fog = fog
        self.arena(world)
        self.fog = None

    def _demo(self, dt):
        """A small bot plays behind the title, so the screen shows the game instead of describing it."""
        from .bots import Surprise
        if self.demo is None or self.demo.over:
            self.demo, self.demo_bot, self.demo_lag = w.World(lambda f: w.coin_rule(f[-1])), Surprise(int(self.t)), 0.0
        self.demo_lag += dt
        while self.demo_lag >= w.TICK:
            self.demo_lag -= w.TICK
            self.demo.step(self.demo_bot.target(self.demo))
        return self.demo

    # ---- the arena ----

    def arena(self, world):
        g, live = self.g, world is self.g.world
        last = world.blasts[-1] if world.blasts else None
        since = world.t - last["t"] if last else 9
        shake = 4 * (1 - since / 0.25) if live and last and last["hit"]["ghost"] and since < 0.25 else 0
        self.shift = (shake * math.sin(since * 90), shake * math.cos(since * 70))
        self.screen.blit(self.plain if self.fog else self.back, (0, 0))
        self.screen.set_clip((self.px(MARGIN), self.px(TOP), self.px(w.W), self.px(w.H)))

        # Your trail: recorded positions, filled in between, thinning with age. The dots are solid
        # and blended by hand, because see-through ones would pile up into beads.
        path = [(f[w.X], f[w.Y]) for f in world.frames[-20:]] + [(world.x, world.y)]
        n = (len(path) - 1) * 6
        for i in range(n):
            j, part = divmod(i, 6)
            f = i / n
            x, y = self.at(*curve(path[max(j - 1, 0)], path[j], path[j + 1], path[min(j + 2, len(path) - 1)], part / 6))
            shade = round(f * f * 0.42 * (self.fog(x) if self.fog else 1) * 150) / 150
            color = tuple(round(a + (b - a) * shade) for a, b in zip(ARENA, INK))
            dot = disc(self.px(1.5 + 7.5 * f), color)
            dot.set_alpha(255)
            self.screen.blit(dot, dot.get_rect(center=(self.px(x), self.px(y))))

        for b in world.blasts[-2:]:
            self.blast(b, world.t - b["t"])

        for x, y, ttl in world.coins:
            x, y = self.at(x, y)
            grow = ease((w.COIN_TTL - ttl) / 0.25)
            left = round(max(ttl, 0) / w.COIN_TTL * 60) / 60
            urgent = min(1.0, max(ttl, 0) / 0.6)
            self.disc(x, y, 9 * grow, COIN, urgent)
            if left:
                self.disc(x, y, 17 * grow, COIN, 0.45 * urgent, 2, left)
        for t, (x, y) in getattr(world, "pickups", ()):
            age = (world.t - t) / 0.35
            if age < 1:
                self.disc(*self.at(x, y), 12 + round(16 * ease(age)), COIN, 0.8 * (1 - age), 2)

        if live and g.xray and g.cloud is not None:
            for points, alpha in zip(g.cloud, (0.22, 0.5)):
                for x, y in points:
                    self.disc(*self.at(float(x), float(y)), 3, GHOST, alpha)

        x, y = self.at(world.x, world.y)
        self.put(glow(self.px(54), INK), x, y, 0.2)
        if world.mine:  # shows when, never where
            left = max(0.0, 1 - (len(world.frames) - world.mine["frame"]) / w.FUSE_FRAMES)
            self.disc(x, y, w.PLAYER_R + 5 + round(30 * left), GHOST, 0.95, 2)
        self.disc(x, y, w.PLAYER_R, INK)

        if live and world.t < w.WARMUP and g.mode == "play":
            self.text("Get moving", WIDTH / 2, TOP + 40, 24, DIM, align="center", alpha=min(1, (w.WARMUP - world.t) * 2))
        if live and g.mode == "play" and not g.bot:
            tx, ty = g.aim_point
            self.disc(*self.at(*w.clamp(tx, ty)), 7 if g.hand else 4, INK, 0.7 if g.hand else 0.4, 1.5)
        if live and g.peeked:
            self.text("Predictions shown, so this round is not scored", WIDTH / 2, TOP + w.H - 36, 15, DIM, align="center")
        self.screen.set_clip(None)

        # The edge of the arena warms up while a mine is ticking.
        if world.mine and not self.fog:
            left = max(0.0, 1 - (len(world.frames) - world.mine["frame"]) / w.FUSE_FRAMES)
            self.edge.set_alpha(int(140 * left))
            self.screen.blit(self.edge, (self.px(MARGIN), self.px(TOP)))

    def blast(self, b, age):
        """The mine opens where the ghost thought you would be: the hollow circle is that guess."""
        if age > 1.1:
            return
        fade = 1 - ease(max(0, age - 0.25) / 0.85)
        hit = b["hit"]["ghost"]
        gx, gy = self.at(*b["at"]["ghost"])
        r = 2 * round(w.BLAST_R * ease(age / 0.2) / 2)
        if r > 2:
            self.disc(gx, gy, r, GHOST, (0.62 if hit else 0.13) * fade)
            self.disc(gx, gy, r, GHOST, (1 if hit else 0.55) * fade, 1.5)
        self.disc(gx, gy, w.PLAYER_R, INK if hit else GHOST, 0.9 * fade, 1.5)
        for k in w.RULES:
            self.disc(*self.at(*b["at"][k]), 4, DIM, 0.8 * fade)
        yx, yy = self.at(*b["you"])
        d = math.hypot(yx - gx, yy - gy)
        for i in range(2, int(d // 12)):
            f = i * 12 / d
            self.disc(gx + (yx - gx) * f, gy + (yy - gy) * f, 1.2, INK, 0.5 * fade)
        if hit:
            above = gy - w.BLAST_R - 34 > TOP
            y = gy - w.BLAST_R - 32 if above else gy + w.BLAST_R + 8
            self.text("Too obvious" if b["obvious"] else "It read you", min(max(gx, 90), WIDTH - 90), y,
                      22, INK, BOLD, "center", fade)

    # ---- score bar ----

    def hud(self, dt):
        world, mines = self.g.world, self.g.mines[-RECENT_MINES:]
        x = MARGIN + self.text(f"{world.t:.0f}", MARGIN, 14, 44, INK, DISPLAY) + 5
        self.text("s", x, 38, 18, DIM)
        self.disc(MARGIN + 124, 46, 7, COIN)
        self.text(str(world.coins_taken), MARGIN + 140, 32, 22, INK, BOLD)

        right = WIDTH - MARGIN
        ready = len(mines) >= 5
        for label, key, color in (("simple rule", "rule", DIM), ("ghost hits", "ghost", GHOST)):
            value = percent(self.g.rate(mines, key)) if ready else "–"
            right -= self.text(value, right, 32, 22, INK if key == "ghost" else DIM, BOLD, "right") + 9
            right -= self.text(label, right, 36, 16, DIM, align="right") + 13
            self.disc(right, 46, 4, color)
            right -= 30

        # Health: white is what you have, red is what you just lost.
        self.health = max(world.health, self.health - max(12, (self.health - world.health) * 3) * dt)
        low = world.health < 25 and self.t % 0.6 < 0.3
        for value, color in ((w.HEALTH, FAINT), (self.health, GHOST), (world.health, GHOST if low else INK)):
            pygame.draw.rect(self.screen, color, (self.px(MARGIN), self.px(74), self.px(value / w.HEALTH * w.W), self.px(4)),
                             border_radius=self.px(2))

    # ---- screens ----

    def title(self, now, a, slide):
        x, y = 84, 208 + slide
        self.text("Predicta", x, y, 84, INK, DISPLAY, alpha=a)
        ahead = 9 + 4 * math.sin(now * 1.6)
        self.text("boom", x + ahead, y + 88, 84, GHOST, DISPLAY, alpha=0.75 * a)
        self.text("boom", x, y + 88, 84, INK, DISPLAY, alpha=a)
        how = "Point with your index finger" if self.g.hand else "Move with the mouse"
        end = self.paragraph(f"{how} and collect coins to stay alive. At every tick, the ghost hides a mine "
                             f"where it thinks you will be in {w.FUSE} seconds. Don't be there.",
                             x, y + 210, 470, alpha=a)
        n = len(self.g.history)
        self.disc(x + 5, end + 29, 4, GHOST, a)
        self.text(f"It remembers {n} round{'s' * (n != 1)} of you" if n else "It has never met you",
                  x + 20, end + 16, 20, INK, alpha=a)
        items = [("Space", "play"), ("P", "pause"), ("G", "see its predictions"), ("F", "full screen"), ("Esc", "quit")]
        self.keys(x, HEIGHT - 92, items, a)
        if self.g.hand:
            self.camera(WIDTH - 84 - 340, 226 + slide, a)

    def pause(self, a, slide):
        lost = self.g.hand and self.g.waiting
        x, y = 84, 270 + slide
        if lost:
            self.text("Where did", x, y, 72, INK, DISPLAY, alpha=a)
            self.text("your hand go?", x, y + 76, 72, INK, DISPLAY, alpha=a)
        else:
            self.text("Paused", x, y + 76, 72, INK, DISPLAY, alpha=a)
        self.text("Show it to the camera to continue" if lost else "The ghost is waiting", x, y + 176, 20, DIM, alpha=a)
        self.keys(x, HEIGHT - 92, ([] if lost else [("Space", "continue")]) + [("Esc", "end round")], a)
        if self.g.hand:
            self.camera(WIDTH - 84 - 340, 226 + slide, a)

    def camera(self, x, y, a):
        """The camera picture, so you can see where to hold your hand."""
        hand, width, height = self.g.hand, 340, 255
        if hand.status != READY:
            self.panel(x, y, width, height, 18, ARENA, a)
            self.panel(x, y, width, height, 18, FAINT, a, 1.5)
            if hand.status == FAILED:
                self.paragraph(f"Camera problem: {hand.error}", x + 24, y + 60, width - 48, 16, INK, alpha=a)
            else:
                self.text("Starting the camera", x + width / 2, y + 112, 18, DIM, align="center", alpha=a)
            return
        size = self.px(width), self.px(height)
        picture = pygame.image.frombuffer(hand.preview.raw, (PREVIEW_W, PREVIEW_H), "RGB")
        picture = pygame.transform.smoothscale(picture, size).convert_alpha()
        corners = panel(*size, self.px(18), INK)
        pygame.surfarray.pixels_alpha(picture)[:] = pygame.surfarray.pixels_alpha(corners)
        picture.set_alpha(int(255 * a * (0.95 if hand.visible else 0.55)))
        self.screen.blit(picture, (self.px(x), self.px(y)))
        seen = hand.visible
        self.panel(x + BOX[0] * width, y + BOX[1] * height, (BOX[2] - BOX[0]) * width, (BOX[3] - BOX[1]) * height,
                   10, INK, (0.95 if seen else 0.4) * a, 1.5)
        if seen:
            u, v = hand.fingertip
            self.disc(x + u * width, y + v * height, 11, GHOST, a, 2)
            self.disc(x + u * width, y + v * height, 5, INK, a)
        self.text("The frame is the whole arena" if seen else "Show your index finger", x, y + height + 16, 18, INK, BOLD, alpha=a)
        self.text("Keep your whole hand in the picture", x, y + height + 42, 15, DIM, alpha=a)
        self.keys(x, y + height + 74, [("M", "swap left and right")], a)
        self.text("Pictures are never saved", x, y + height + 116, 15, DIM, alpha=a)

    def over(self, a, slide):
        e, x, y = self.g.history[-1], 84, 170 + slide
        self.text("You lasted", x, y, 24, DIM, alpha=a)
        shown = e["seconds"] * ease((self.t - self.since) / 0.8)
        width = self.text(f"{shown:.0f}", x - 6, y + 22, 190, INK, DISPLAY, alpha=a)
        self.text("s", x + width + 2, y + 158, 48, DIM, DISPLAY, alpha=a)
        best = max((h["seconds"] for h in self.g.history if not h["peeked"]), default=0)
        self.disc(x + 7, y + 268, 7, COIN, a)
        note = "not scored" if e["peeked"] else "your best yet" if e["seconds"] >= best else f"best {best:.0f} s"
        self.text(f"{e['coins']} coins,  {note}", x + 24, y + 254, 20, INK, alpha=a)
        end = self.paragraph(self.g.verdict(), x, y + 312, 390, 20, INK, alpha=a)
        self.paragraph(f"This round the ghost hit {percent(e['ghost'])} of {e['mines']} mines. "
                       f"The best simple rule would have hit {percent(e['rule'])}.", x, end + 8, 390, 16, DIM, alpha=a)
        self.chart(WIDTH - 84 - 420, 216 + slide, 330, 270, a)
        self.keys(x, HEIGHT - 92, [("Space", "again"), ("Esc", "quit")], a)

    def chart(self, x, y, width, height, a):
        """Hit rate per round: the ghost in colour, the simple rule in grey for comparison."""
        rounds = [(i + 1, h) for i, h in enumerate(h for h in self.g.history if not h["peeked"] and h["mines"])]
        rounds = rounds[-CHART_ROUNDS:]
        if not rounds:
            return
        top = 0.5 if max(max(h["ghost"], h["rule"]) for _, h in rounds) <= 0.5 else 1.0
        self.text("Mines that hit, per round", x, y - 44, 18, INK, BOLD, alpha=a)
        for v in (0, top / 2, top):
            ly = y + height * (1 - v / top)
            self.panel(x, ly, width, 1, 0.5, FAINT, a)
            self.text(percent(v), x - 12, ly - 10, 14, DIM, align="right", alpha=a)
        step = width / max(len(rounds) - 1, 1)
        ends = {}
        for key, color in (("rule", DIM), ("ghost", GHOST)):
            pts = [(x + (i * step if len(rounds) > 1 else width / 2), y + height * (1 - h[key] / top))
                   for i, (_, h) in enumerate(rounds)]
            shade = tuple(round(b + (c - b) * a) for b, c in zip(ARENA, color))
            for p, q in zip(pts, pts[1:]):
                pygame.draw.aaline(self.screen, shade, (p[0] * self.k, p[1] * self.k), (q[0] * self.k, q[1] * self.k),
                                   max(1, self.px(2)))
            for px, py in pts if len(pts) <= 8 else pts[-1:]:
                self.disc(px, py, 6, ARENA, a)  # a gap where marks overlap
                self.disc(px, py, 4, color, a)
            ends[key] = pts[-1]
        # Name the lines at their ends, nudged apart when they meet.
        gy, ry = ends["ghost"][1], ends["rule"][1]
        if abs(gy - ry) < 22:
            mid, sign = (gy + ry) / 2, 1 if gy <= ry else -1
            gy, ry = mid - 11 * sign, mid + 11 * sign
        for label, ly, color, ink in (("Ghost", gy, GHOST, INK), ("Simple rule", ry, DIM, DIM)):
            lx = ends["ghost"][0] + 16
            self.disc(lx + 4, ly, 4, color, a)
            self.text(label, lx + 14, ly - 11, 15, ink, alpha=a)
        first, last = rounds[0][0], rounds[-1][0]
        self.text(f"Round {first}", x if first != last else x + width / 2, y + height + 12, 14, DIM,
                  align="left" if first != last else "center", alpha=a)
        if first != last:
            self.text(f"Round {last}", x + width, y + height + 12, 14, DIM, align="right", alpha=a)
