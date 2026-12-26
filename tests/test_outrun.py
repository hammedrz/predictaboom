import numpy as np
import torch

from outrun import world as w
from outrun.bots import Habit
from outrun.ghost import HISTORY, HORIZONS, LOOKBACK, SCALE, Learner, features, load_player


def play(aim=lambda f: (0, 0), seconds=30, seed=1, target=None):
    world, bot = w.World(aim, seed=seed), Habit(seed)
    world.health = 1e9
    while world.t < seconds:
        world.step(target or bot.target(world))
    return world


def test_a_mine_goes_off_exactly_one_fuse_after_the_commit():
    """The spot is judged on the same delay the network is trained to predict."""
    world = play()
    assert len(world.blasts) > 10
    for b in world.blasts:
        i = b["at"]["frame"]
        assert world.frames[i][w.FUSE_LEFT] == 1.0
        assert b["you"] == tuple(world.frames[i + w.FUSE_FRAMES][w.X:w.Y + 1])


def test_perfect_foresight_always_hits_and_a_wrong_guess_never_does():
    still = (500, 350)
    hit = play(aim=lambda f: still, target=still)
    assert all(b["hit"]["ghost"] for b in hit.blasts)
    miss = play(aim=lambda f: (0, 0), target=still)
    assert not any(b["hit"]["ghost"] for b in miss.blasts)


def test_speed_limit_holds():
    f = np.array(play().frames)
    assert np.hypot(f[:, w.VX], f[:, w.VY]).max() <= w.MAX_SPEED + 1e-6


def test_training_labels_are_the_true_future_and_never_cross_rounds():
    a, b = play(seconds=10, seed=1).frames, play(seconds=10, seed=2).frames
    learner = Learner(seed=0)
    for frames in (a, b):
        learner.new_round()
        for i in range(0, len(frames), 7):  # arrives in small pieces, as in the game
            learner.add(frames[i:i + 7])
    n = len(a)
    ok = lambda size: list(range(HISTORY - 1, size - HORIZONS[-1]))
    assert learner.valid == ok(n) + [n + i for i in ok(len(b))]
    both = np.array(a + b, np.float32)
    assert np.allclose(learner.pos[:len(both)], both[:, [w.X, w.Y]])


def test_live_prediction_sees_the_same_inputs_as_training():
    frames = play(seconds=5).frames
    learner = Learner(seed=0)
    learner.new_round()
    learner.add(frames)
    live = features(frames[-HISTORY:])[LOOKBACK - 1]
    assert np.allclose(live, learner.feat[len(frames) - 1 + LOOKBACK])


def test_overfits_a_simple_pattern():
    """Running right at full speed: the ghost should learn the exact offset."""
    rows = np.zeros((200, w.ROW), np.float32)
    rows[:, w.X] = np.arange(200) * 5
    rows[:, w.Y], rows[:, w.VX] = 350, 150
    learner = Learner(seed=0)
    learner.new_round()
    learner.add(rows)
    torch.manual_seed(0)
    for _ in range(150):
        learner.step()
    x, y = learner.net.aim(list(rows[60:100]))
    assert abs(x - (rows[99, w.X] + 5 * w.FUSE_FRAMES)) < 30 and abs(y - 350) < 30


def test_saved_rounds_are_loaded(tmp_path):
    frames = np.array(play(seconds=5).frames, np.float32)
    np.savez(tmp_path / "round-1.npz", frames=frames)
    learner = Learner(seed=0)
    assert load_player(learner, tmp_path) == 1
    assert learner.n == len(frames) and learner.valid
