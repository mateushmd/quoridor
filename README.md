# Quoridor

University of Pisa | Computer Science | Master's Degree | \[643AA\] - Artificial Intelligence Fundamentals

Simple Quoridor game with Pygame for AIs to play.

## Usage

Everything runs inside the nix shell (`shell.nix` provides pygame, PyTorch, Stable-Baselines3 and sb3-contrib):

```sh
nix-shell
```

### Playing

Players are numbered 1 (white/red, moves first) and 2 (black/blue). Kinds: `human`, `minimax`, `ppo`, `greedy`, `random`.

```sh
python -m quoridor --human=1 --minimax=2 --depth 3                   # you vs minimax
python -m quoridor --human=1 --ppo=2 --model models/ppo/best.zip     # you vs PPO
python -m quoridor --minimax=1 --ppo=2                               # watch minimax vs PPO
python -m quoridor --ppo=1 --ppo=2 --model1 a.zip --model2 b.zip     # two PPO checkpoints
```

Humans: left click a highlighted cell to move, right-drag between two adjacent cells to place a wall.

### Comparing agents (no window)

```sh
python -m quoridor --minimax=1 --ppo=2 --headless --games 100 --swap --jobs 8
```

`--swap` alternates colors every game. `--opening-plies 4` starts each game with 4 random pawn moves, so deterministic players don't replay the same game. The summary shows wins, draws (games over `--max-plies`) and average time per move.

### Training PPO

```sh
python -m quoridor.train --run ppo2 --timesteps 5000000 --envs 6
tensorboard --logdir models     # training curves (eval/win_rate_*, train_vs/*)
python -m quoridor.train --run ppo2 --resume models/ppo2/final.zip --timesteps 2000000
```

- **Algorithm:** MaskablePPO, so illegal actions are masked out.
- **Input:** board-shaped (pawns, walls, walls left, and each player's distance-to-goal from every square), read by a small residual CNN (`--obs planes`, the default). `--obs flat` gives the original MLP setup. Old models keep working either way.
- **Opponents:** a mix of earlier snapshots of itself (self-play), a greedy shortest-path runner, and minimax at depths 1 and 2 (`--opponents self:0.4,greedy:0.2,minimax1:0.2,minimax2:0.2`). Scripted opponents play a random move 10% of the time (`--scripted-epsilon`), so the agent can't just memorise one winning line.
- **Evaluation:** runs in parallel against greedy and minimax at depths 1–3. Each game starts with a few random pawn moves (`--eval-opening-plies`), so the games differ.
- **Output:** everything goes to `models/<run>/` (`best.zip`, `final.zip`, `checkpoints/`, `snapshots/`, `tb/`).

See `python -m quoridor.train --help` for all options.

### Tests

```sh
python -m unittest discover tests
```
