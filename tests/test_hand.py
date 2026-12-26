import numpy as np
import pytest

from outrun import play
from outrun import world as w
from outrun.hand import BOX, FAILED, PREVIEW_H, PREVIEW_W, READY, STARTING, Smoother, to_arena


def test_the_box_covers_the_whole_arena_and_outside_is_clamped():
    assert to_arena(BOX[0], BOX[1]) == (0, 0)
    assert to_arena(BOX[2], BOX[3]) == pytest.approx((w.W, w.H))
    assert to_arena(0, 1) == (0, w.H)


def test_smoothing_calms_a_still_finger():
    rng = np.random.default_rng(0)
    s = Smoother()
    raw = np.array([500, 350]) + rng.normal(0, 6, (300, 2))
    out = np.array([s(i / 30, *p) for i, p in enumerate(raw)])[30:]
    assert out.std(0).max() < 0.6 * raw.std(0).min()


def test_smoothing_hardly_delays_a_moving_finger():
    s = Smoother()
    for i in range(60):
        t = i / 30
        x, _ = s(t, 600 * t, 350)
    assert (600 * t - x) / 600 < 0.025  # seconds behind, at 600 px/s


class FakeHand:
    status, visible, point, fingertip, error = READY, True, (900, 600), (0.5, 0.4), "unplugged"

    class preview:
        raw = bytes(PREVIEW_W * PREVIEW_H * 3)

    def close(self):
        pass


@pytest.fixture
def game(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    monkeypatch.setattr(play, "DATA", tmp_path)
    monkeypatch.setattr(play, "HandInput", lambda camera: FakeHand())
    g = play.Game(webcam=True)
    yield g
    g.trainer.close()


def test_finger_steers_and_losing_the_hand_pauses(game, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(play.time, "time", lambda: clock[0])
    assert game.folder.name == "me-webcam"

    def run(seconds):
        for _ in range(round(seconds * 60)):
            clock[0] += 1 / 60
            game.update(1 / 60, (0, 0))

    game.hand.visible = False
    game.key(play.pygame.K_SPACE)
    assert game.mode == "title"  # no hand, no round

    game.hand.visible = True
    game.key(play.pygame.K_SPACE)
    run(1)
    assert game.world.x > 700 and game.world.y > 450  # followed the finger, not the mouse

    game.hand.visible = False
    run(0.1)
    t = game.world.t
    run(2)
    assert game.mode == "pause" and game.world.t == t
    game.hand.visible = True
    run(0.3)
    assert game.mode == "pause"  # a flicker is not enough
    run(0.5)
    assert game.mode == "play"
    game.pause()  # a pause you asked for must not end by itself
    run(2)
    assert game.mode == "pause"


def test_every_screen_draws(game):
    for status in (STARTING, FAILED, READY):
        game.hand.status = status
        game.view.draw()
    game.key(play.pygame.K_SPACE)
    game.xray = True
    for _ in range(60 * 90):
        if game.mode != "play":
            break
        game.update(1 / 60, (0, 0))
        if game.world.ticks % 7 == 0:
            game.view.draw()
    assert game.mode == "over"  # standing still loses
    game.view.draw()
    game.start_round()
    for waiting in (True, False):
        game.pause(waiting)
        game.view.draw()
