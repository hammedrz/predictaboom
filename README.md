# Predictaboom

**The enemy is a small neural network that learns your habits while you play. It hides mines where you are about to be.**

![A round of Predictaboom: a white dot collects gold coins while red mines go off where the ghost predicted it would be](docs/play.gif)

You are the white dot. Collect coins, or your health drains away. When you hear a tick, the ghost
has secretly planted a mine where it thinks you will be in 0.7 seconds. You know when it goes off,
but not where.

It trains on every move you make, during the round, on your own CPU. If you always dodge left, it
will find out.

<sub>The clip shows a simulated player with strong habits, against a ghost that had already watched it for 3 minutes.</sub>

## Install

Download it from the [latest release](https://github.com/hammedrz/predictaboom/releases/latest):

| System | File |
|---|---|
| Windows | `Predictaboom-…-windows-setup.exe` installs it for you, without admin rights |
| Windows, nothing to install | `Predictaboom-…-windows-portable.zip`: unzip it anywhere and start `predictaboom.exe` |
| Ubuntu 22.04, Debian 12 or newer (64-bit Intel/AMD) | `predictaboom_…_amd64.deb`: `sudo apt install ./predictaboom_*_amd64.deb` |

The Windows files are not signed, so Windows may warn you the first time: choose *More info*, then
*Run anyway*. The downloads are steered with the mouse. Finger steering needs the source version below.

### Or run it from source

You need [uv](https://docs.astral.sh/uv/), which fetches Python and everything else on the first run.

```
git clone https://github.com/hammedrz/predictaboom
cd predictaboom
uv run predictaboom
```

On Windows you can also double-click `play.bat`.

## Controls

| Key | |
|---|---|
| Mouse | move |
| Space | play |
| P | pause |
| G | show what the ghost predicts (that round is not scored) |
| F | full screen |
| Esc | end the round, or quit |

From source (the installed game takes the same options, as `predictaboom --player sara`):

```
uv run predictaboom --player sara   # a separate ghost for someone else
uv run predictaboom --bot habit     # watch a simulated player; nothing is saved
```

### Steer with your index finger

```
uv sync --extra webcam              # once: installs the hand tracker (about 130 MB)
uv run predictaboom --webcam
```

The start screen shows the camera picture with a box in it. The box is the whole arena: your
fingertip at its top left corner means the top left of the arena. Keep your whole hand in the
picture. If the camera loses your hand, the round pauses until you show it again.

- Left and right swapped? Press M.
- Several cameras? Pick one with `--camera 1`.
- Finger rounds train a separate ghost, because a hand moves differently from a mouse.
- On Windows, `play-webcam.bat` starts this mode once the hand tracker is installed.

## See inside its head

Press G and the ghost's guesses appear as red dots: the faint ones are where it expects you in
about a third of a second, the brighter ones where it expects you when the mine goes off. It can
believe in several futures at once, and aims at the spot that catches the most of them.

![The ghost's predictions as clouds of red dots around the player](docs/predictions.png)

## Does it really know you?

A predictor can look clever just by assuming you keep moving. So every mine is also aimed by two
rules that learn nothing: "keeps going straight" and "heads for the nearest coin". The score bar
compares their hit rates with the ghost's. Only the gap between them is evidence of learning, and
it takes about 40 mines (one to two minutes) before the gap means much. After each blast, small
grey dots show where the two rules would have aimed.

Tested with simulated players, 6 minutes each, starting from an untrained ghost:

| Simulated player | Ghost hit rate, minutes 0-2 | Ghost, minutes 4-6 | Best simple rule, minutes 4-6 |
|---|---|---|---|
| Has habits, usually dodges left | 30% | **49%** (46-52%) | 11% |
| Same, but dodges left or right at random | 18% | **27%** (23-32%) | 10% |
| Runs for coins, never dodges | 17% | **34%** (25-40%) | 15% |
| Runs for coins, varies its dodges | 14% | 16% (13-19%) | **22%** |

Averages over 4 runs (seeds 0 to 3), about 270 mines per number; brackets show the lowest and
highest run.

The last row is the point of the game: against someone who keeps varying their dodges, the ghost
does worse than a simple rule. **You win by being hard to predict.**

These are simulated players. There are no published results for real people yet, who may well be
harder to read. To run the test yourself:

```
uv run python -m outrun.simulate habit --minutes 6 --seed 0
```

## How it works

The ghost is a GRU with about 80,000 weights. It sees your last second of movement and the coins,
and outputs five weighted guesses of where you will be. The answer arrives 0.7 seconds later, so
every moment you play becomes training data for free.

- **It cannot see your mouse cursor**, only where you have been. The cursor would reveal where you are heading.
- **Mines are hidden until they go off.** If you could see them, you would dodge the mine instead of your own habits.
- **It knows when a mine is ticking**, so it also learns how you dodge.
- **It trains in a separate process**, half on your last two minutes and half on everything, and sends the game a fresh network about once a second.
- **No GPU, and no PyTorch.** The network, its gradients and its optimiser are about 120 lines of NumPy in
  `outrun/ghost.py`, which keeps the download about six times smaller. Tests check that it gives the
  same predictions and gradients as PyTorch, and trains the same way.

| File | Job |
|---|---|
| `outrun/world.py` | The rules: movement, coins, mines, the two simple rules. All difficulty settings are at the top. |
| `outrun/ghost.py` | The network and its training. |
| `outrun/trainer.py` | Runs the training next to the game. |
| `outrun/hand.py` | Camera and fingertip tracking (MediaPipe), in its own process. |
| `outrun/play.py` | Rounds, input, sound, saving. |
| `outrun/view.py` | Everything you see. White is you, red is the ghost, gold is coins. |
| `outrun/bots.py`, `outrun/simulate.py` | Simulated players and the learning test. |

Run the tests with `uv run pytest`, or `uv run --group reference pytest` to include the comparison with
PyTorch, which downloads it first. `packaging/build.py` makes the downloads, and
[a workflow](.github/workflows/packages.yml) builds them, installs them on clean machines and checks
that the game starts and learns before a release goes out.

## Your data

Your recordings stay on your computer and contain only positions in the game. They are in
`data/<player>/`, inside the project folder, `%LOCALAPPDATA%\Predictaboom` (installed or portable on
Windows) or `~/.local/share/predictaboom` (the `.deb`).
Camera pictures are used on the spot to find your hand and are never saved. Delete the folder to
make that ghost forget you.

## Licence and credits

The game is under the [MIT licence](LICENSE).

The typeface is [Red Hat Font](https://github.com/RedHatOfficial/RedHatFont), under the
[SIL Open Font License](outrun/fonts/OFL.txt). Hand tracking is by
[MediaPipe](https://github.com/google-ai-edge/mediapipe).
