"""The ghost's hand-written network, checked against PyTorch.

    uv run --group reference pytest
"""
import math

import numpy as np
import pytest

from outrun.ghost import HORIZONS, LOOKBACK, MIXTURES, N_FEAT, AdamW, Ghost

torch = pytest.importorskip("torch")
nn = torch.nn


class Reference(nn.Module):
    """The same network, with PyTorch working out the gradients."""

    def __init__(self, hidden=128):
        super().__init__()
        self.gru = nn.GRU(N_FEAT, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, len(HORIZONS) * MIXTURES * 5))

    def forward(self, x):
        h, _ = self.gru(x)
        o = self.head(h[:, -1]).view(-1, len(HORIZONS), MIXTURES, 5)
        return torch.log_softmax(o[..., 0], -1), o[..., 1:3], o[..., 3:5].clamp(-4, 1.5)

    def loss(self, x, y):
        logw, mu, ls = self(x)
        z = (y[:, :, None] - mu) * torch.exp(-ls)
        comp = -0.5 * (z ** 2).sum(-1) - ls.sum(-1) - math.log(2 * math.pi)
        return -torch.logsumexp(logw + comp, -1).mean()


def pair(seed=0, loud=1.0):
    ours, theirs = Ghost(rng=np.random.default_rng(seed)), Reference()
    ours.flat *= loud
    theirs.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in ours.p.items()})
    return ours, theirs


def batch(rng, n=64):
    x = rng.normal(size=(n, len(LOOKBACK), N_FEAT)).astype(np.float32)
    return x, (x[:, -1, None, :2] * [[0.5], [1.0]] + rng.normal(0, 0.1, (n, len(HORIZONS), 2))).astype(np.float32)


def test_it_has_the_same_weights_as_pytorch():
    ours, theirs = Ghost(), Reference()
    assert {k: v.shape for k, v in ours.p.items()} == {k: tuple(v.shape) for k, v in theirs.state_dict().items()}
    for name, v in theirs.state_dict().items():  # and they start out equally large
        assert ours.p[name].std() == pytest.approx(float(v.std()), rel=0.15), name


@pytest.mark.parametrize("loud", [1.0, 6.0])  # 6: saturated gates and sigmas outside their limits
def test_same_guesses_and_gradients(loud):
    ours, theirs = pair(loud=loud)
    x, y = batch(np.random.default_rng(1))
    for a, b in zip(ours.forward(x), theirs(torch.from_numpy(x))):
        assert np.allclose(a, b.detach().numpy(), rtol=1e-3, atol=1e-4)
    if loud > 1:
        assert ((ours.raw_ls < -4) | (ours.raw_ls > 1.5)).any()
    loss = theirs.loss(torch.from_numpy(x), torch.from_numpy(y))
    loss.backward()
    assert ours.loss(x, y) == pytest.approx(loss.item(), rel=1e-4)
    for name, v in theirs.named_parameters():
        gap = np.linalg.norm(ours.g[name] - v.grad.numpy()) / np.linalg.norm(v.grad.numpy())
        assert gap < 1e-3, name


def test_training_takes_the_same_path():
    ours, theirs = pair()
    adam = AdamW(ours, 2e-3)
    reference = torch.optim.AdamW(theirs.parameters(), lr=2e-3, weight_decay=1e-3)
    rng = np.random.default_rng(2)
    first = None
    for _ in range(100):
        x, y = batch(rng)
        a = ours.loss(x, y)
        adam.step()
        loss = theirs.loss(torch.from_numpy(x), torch.from_numpy(y))
        reference.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(theirs.parameters(), 1.0)
        reference.step()
        first = first or a
        assert a == pytest.approx(loss.item(), abs=0.02)
    assert a < first - 1  # it did learn something
