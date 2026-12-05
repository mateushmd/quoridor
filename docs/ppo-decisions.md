# PPO decision log

Decisions and results for the PPO agent in the minimax-vs-PPO Quoridor comparison.
Maintained with the `ppo-decision-log` skill. Numbers are tagged *measured* (with source),
*user-reported* or *estimated*.

## Current status
- **Run 1** (flat input, MLP, 2M steps) is done. It beats random (90–100%). Against greedy it wins only as white, always with the same 39-ply line. It never beats minimax depth 1 (0/40). Models are in `models/ppo/`.
- **Run 2** (board planes, CNN, minimax opponents) finished 5M steps. It wins 42–67% against greedy and minimax depth 1, and **0% against minimax depth 2** (measured, arena with random openings). Models are in `models/ppo2/ppo2/` (nested copy).
- **Root cause found:** 89% of PPO's walls don't lengthen the opponent's path (+0.11 per wall, against +1.00 for minimax depth 2, measured). Training win rates of about 95% came mostly from the training opponents' random blunders (D-011).
- **Goal:** a PPO agent that beats minimax depth 3. Pure PPO reaching that is uncertain (see Open questions).
- **Run 3** (imitation start D-020, wall-effect planes D-015, openings instead of blunders D-022, curriculum D-016; still PPO) finished 1.5M steps on 2026-12-05.
  - **100-game arena** (measured, `final.zip`): **minimax depth 1 100%, depth 2 76% (17% losses, 7% draws), depth 3 54% (30% losses, 16% draws).**
  - This is the fallback result. PPO beats minimax depth 3 more often than it loses.
  - The in-training evaluation showed only 17% against depth 3, because it replays the same 6 openings every time (correction under D-012).
- **Plan (D-023), 2 nights left:**
  - Night 1: 100-game arena for `ppo3` (the fallback result), then the `ppo3b` fine-tune against more depth-3 games.
  - Day 2: pick `ppo3` or `ppo3b` and commit.
  - Night 2 (tight): only the final arena for the chosen model.

## Training runs
| Run | Dates | Setup (decisions) | Steps | Result | Model files |
|-----|-------|-------------------|-------|--------|-------------|
| 1 | 2026-12-03 | D-001 to D-008 | 2M | random 90–100%, greedy 50% (white only), minimax depth 1 0% | `models/ppo/best.zip`, `final.zip` |
| 3b | 2026-12-05 (planned) | D-023 (fine-tune of run 3) | planned 600k | pending | `models/ppo3b/` |
| 3 | 2026-12-04 to 2026-12-05 | D-001 to D-005, D-008, D-012 to D-016, D-020, D-022 | about 1.5M | arena (100 games): minimax depth 1 100%, depth 2 76%, depth 3 54% (30% losses, 16% draws) | `models/ppo3/best.zip` (about 1.2M steps), `final.zip` (1.5M) |
| 2 | 2026-12-03 to 2026-12-04 | D-001 to D-005, D-008, D-010 to D-014 | 5M | greedy 46–67%, minimax depth 1 42–67%, minimax depth 2 0% (arena, deterministic) | `models/ppo2/ppo2/best.zip` (1.2M steps), `final.zip` |

### Run 3 notes
- **Pipeline** (on the PC):
  1. `python -m quoridor.imitate collect --depth 2 --games 20000 --out data/minimax_d2.npz`
  2. `python -m quoridor.imitate pretrain --data data/minimax_d2.npz --out models/imitation/imitation.zip`
  3. `python -m quoridor.train --run ppo3 --init-policy models/imitation/imitation.zip --envs 6`
- **Defaults:**
  - Input: `--obs walls` (12 planes).
  - Opponents: `--opponents self:0.3,greedy:0.1,minimax1:0.2,minimax2:0.4`.
  - Curriculum: `--curriculum-threshold 0.5 --curriculum-max-depth 3`.
  - Variety: `--opening-plies 6 --scripted-epsilon 0`.
  - PPO: `--ent-coef 0.02`, learning rate 3e-4 → 3e-5.
- **Smoke tests on the laptop** (*measured*):
  - The new tests pass (wall effects match actually placing each wall, `encode_action` inverts `decode_action`, SB3 env checker).
  - Speed per env: the wall planes cost 1.4–1.8× (37 against 51 steps/s with minimax depth 2 opponents).
  - Initialising from the imitation weights works, and the curriculum promotes depth 1 → 2 as designed.
  - In 60 minimax depth 2 self-play games, 24.9% of moves were walls.
- **Collection speed:** not measured on purpose, because the user preferred to start training rather than benchmark.
- **2026-12-04, PPO phase** (*user-reported*):
  - The curriculum promoted to minimax depth 3 early, so the training win rate against clean minimax depth 2 reached ≥50% over at least 100 games. Run 2 never got close.
  - With `minimax3:0.4` in the mix, training slowed to about 17 steps/s and kept falling (projected about 70 h). Depth 3 takes up to about 1 s per move.
  - Stopped with Ctrl-C and resumed from `final.zip`: `python -m quoridor.train --run ppo3 --resume models/ppo3/final.zip --timesteps 1500000 --envs 6 --opponents self:0.4,greedy:0.1,minimax1:0.1,minimax2:0.3,minimax3:0.1`. The ETA is now about 5 h.
  - Step count at promotion and at the stop: unknown. TensorBoard continues in a new folder (`ppo_2`).

  > **Correction (2026-12-05):** TensorBoard did not start a new folder. With `--resume`, SB3 continues in `ppo_1`, in a second event file. The first attempt was very short (an 11 KB event file), so the resumed run covers almost the whole 1.5M steps, and the learning rate decayed over the full range 3e-4 → 3e-5. The "about 5 h" ETA was also too optimistic: the logged speed was 41–50 steps/s, which works out to roughly 8–10 h (*estimated* from fps).
- **2026-12-05, at "1M samples"** (*user-reported*; unclear whether that's total steps or steps since the resume):
  - Win rate against minimax depth 3: 0.19, and rising.
  - Against minimax depth 2: 0.72. Against depth 1: 0.88.
  - These must be `train_vs/` rates. With 12 games per opponent, `eval/` can only show multiples of 1/12, and these values aren't.
  - Conditions: opponents play cleanly (`--scripted-epsilon 0`), PPO samples its moves, and games start from random openings. Unlike run 2's training rates, blunders don't inflate these.
  - The clean `eval/` and arena results are still pending.
- **Final curves** (*measured*, TensorBoard `models/ppo3/tb/ppo_1`, read 2026-12-05). The `eval/` numbers are 12 games, deterministic PPO, 4 random opening plies:

  | Steps | eval greedy | eval depth 1 | eval depth 2 | eval depth 3 |
  |---|---|---|---|---|
  | 0.1M | 1.00 | 0.50 | 0.50 | 0.08 |
  | 0.2–0.6M | 0.67–0.92 | 0.25–0.75 | 0.08–0.17 | 0.00–0.08 |
  | 0.7–1.0M | 1.00 | 0.67–1.00 | 0.50–1.00 | 0.08–0.25 |
  | 1.1–1.5M | 1.00 | 0.75–1.00 | 0.67–0.83 | 0.08–0.25 (0.17 at the end) |

  - `train_vs/` at the end (PPO samples its moves, clean opponents): depth 3 0.35 (from 0.04, still rising), depth 2 0.87, depth 1 0.97, greedy 0.98, self 0.60.
  - **Dip after the imitation start:** at 0.1M steps it won 50% against depth 2 straight from imitation, then fell to 8% by 0.2M before climbing past it from 0.7M on. The first updates were large (`approx_kl` 0.077, falling to 0.006 by the end). So PPO first partly undid the imitation, then surpassed it.
  - **Entropy:** −0.1 (the imitation network is very sure of itself) → −0.88 (exploring) → −0.49. `explained_variance` was 0.55–0.68.
  - **Speed:** about 41–50 steps/s with depth 3 at 10% weight.
  - `best.zip` (saved 2026-12-05 00:59) is about the 1.2M-step evaluation (mean 0.77). `final.zip` is from 03:28.
- **Arena, 2026-12-05** (*measured*, run by the user on the PC):
  - Command: `python -m quoridor --ppo=1 --minimax=2 --depth D --model models/ppo3/final.zip --headless --games 100 --swap --opening-plies 4 --jobs 6`. Output in `models/logs/arena_ppo3.txt`.

  | vs | PPO wins | minimax wins | draws (200 plies) | average length |
  |---|---|---|---|---|
  | minimax depth 1 | 100 | 0 | 0 | 42.1 plies |
  | minimax depth 2 | 76 | 17 | 7 | 60.6 plies |
  | minimax depth 3 | 54 | 30 | 16 | 92.3 plies |

  - Uncertainty with 100 games is roughly ±10 points (*estimated*, binomial). Against depth 3, PPO wins 64% of the games that have a winner.
  - The ms/move numbers (PPO 149–334, minimax depth 3 365) are **not usable** for speed comparisons. The 6 parallel workers each run multi-threaded PyTorch and compete for the cores. Measure speed separately with `--jobs 1`.
  - The draws grow with depth (0 → 7 → 16%), and so does the game length. Some of those games likely end with both sides shuffling.

### Run 1 notes
- **Command:** `python -m quoridor.train --run ppo --timesteps 2000000` with run 1's defaults: 8 envs, `--opponents self:0.6,greedy:0.2,random:0.2`, flat input, MLP 256,256, `--ent-coef 0.01`, constant `--lr 3e-4`, `--n-steps 256`, `--batch-size 256`, `--n-epochs 10`.
- **Speed:** about 350 steps/s with 4 envs on the laptop. *Measured* on the smoke test.
- **Learning curves** (*measured*, TensorBoard `models/ppo/tb/ppo_1`):
  - `eval/win_rate_random`: 0.7 → 1.0
  - `eval/win_rate_greedy`: 0 until about 1.35M steps, then 0.5
  - `eval/win_rate_minimax1`: 0 throughout
  - `train/entropy_loss`: −1.5 → −0.34
  - `train/explained_variance`: 0.33 → 0.77
- **Head-to-head** (*measured*, arena with `final.zip`):
  - Against greedy, PPO wins every game as white (39 plies) and loses every game as black, deterministic or sampled (19–20 of 40).
  - Against minimax depth 1: 0 of 40.
  - Speed: PPO about 4–8 ms per move, minimax depth 1 about 19 ms.
- **Diagnosis:**
  - The agent places walls that don't lengthen the opponent's path, often far from the opponent's route.
  - It memorised one winning line as white against deterministic greedy.
  - The policy became nearly deterministic (low entropy).
  - Likely causes: weak opponents (60% self-play, 20% random), and a flat input in which the opponent's route isn't visible.

### Run 2 notes
- **Command:** `python -m quoridor.train --run ppo2 --timesteps 5000000 --envs 6`, with the defaults from D-010 to D-014.
- **Speed:** about 195 steps/s with 4 envs on the laptop (*measured*, 30k-step smoke test). One PPO update (3,072 samples × 5 epochs) takes 2.1 s, while collecting those samples takes about 15 s. Game simulation is the bottleneck.
- **Estimate:** 5–7 h for 5M steps on the PC (*estimated*).
- **At 1.5M steps:** win rate against minimax depth 2 about 0.06 (*user-reported*). Unknown whether this is `train_vs/` (which includes the opponents' 10% random moves) or `eval/`. Trends of the other metrics not yet reported.
- **Later (2026-12-03, steps unknown, about 4 h of training left):** the same metric went 0.06 → 0.02 → 0.05 (*user-reported*). It's flat within noise. If it's `train_vs/`, that is a window of about 200 games, so ±3 points is normal fluctuation (*estimated*). This looks like a plateau. Other metrics (depth 1, entropy) not yet seen.
- **Resolved (2026-12-04):** the reported numbers were `train_vs/minimax2_win_rate`. `eval/win_rate_minimax2` was 0 at all 50 evaluations.
- **Final curves** (*measured*, TensorBoard `models/ppo2/ppo2/tb/ppo_1`, 5M steps, finished 2026-12-04 02:36):
  - `train_vs/greedy_win_rate`: 0.92 → 0.98
  - `train_vs/minimax1_win_rate`: 0.90 → 0.98
  - `train_vs/minimax2_win_rate`: 0.03–0.055 throughout
  - `eval/win_rate_greedy` and `eval/win_rate_minimax1`: 0.5 at 0.2–1.2M steps, then 0.25–0.33. They are almost identical at every evaluation, because depth 1 rarely places walls and plays like greedy.
  - `eval/win_rate_minimax2` and `eval/win_rate_minimax3`: 0 at every evaluation.
  - `train/entropy_loss`: −1.8 → about −1.1, then −0.89. No collapse, so D-013 worked for exploration.
  - `train/explained_variance`: about 0.5. `approx_kl`: 0.006–0.023. Speed: about 200 steps/s on 6 envs.
  - `best.zip` is from about 1.2M steps (eval mean 0.25). Later evaluations never beat it.
  - `train_vs/random_*`: stale. These are the fallback games from before the first snapshot existed (logged as "random"), and that window never updates afterwards. Ignore it.
- **Arena** (*measured*, 2026-12-04, 24 games each, `--swap --opening-plies 4`). Win rates are deterministic / sampled:

  | Model | vs greedy | vs minimax depth 1 | vs minimax depth 2 |
  |---|---|---|---|
  | `best.zip` | 67% / 29% | 67% / 33% | 0% / 0% |
  | `final.zip` | 46% / 33% | 42% / 25% | 0% / 0% |

- **Training vs eval gap:** about 95% in training against about 33–67% in the arena. The training opponents blunder 10% of the time (D-011), and one blunder in a race usually decides the game. So PPO is rewarded even when it wastes moves, and it learned to beat blundering opponents, not clean ones.
- **Wall quality** (*measured*, 16 games of `final.zip` vs minimax depth 2, random openings, deterministic):

  | | PPO | Minimax depth 2 |
  |---|---|---|
  | Walls per game | 3.3 | 0.4 |
  | Average opponent path increase per wall | +0.11 | +1.00 |
  | Walls that don't lengthen the opponent's path | 89% | 0% |
  | First wall (median ply) | 5.5 | 17 |

  Each useless wall costs PPO a move in what is mostly a race, which is the same failure as run 1. The board planes and CNN (D-010) did not fix it.

## Decisions

### D-001: MaskablePPO from sb3-contrib
- **Date:** 2026-12-03
- **Status:** accepted
- **Context:**
  - The action space has 140 actions, and most are illegal at any moment (blocked moves, overlapping walls, walls that cut off a path).
- **Decision:**
  - Use `sb3_contrib.MaskablePPO` with an `action_masks()` method on the environment, so illegal actions get probability 0.
- **Alternatives considered:**
  - Plain PPO with a penalty for illegal actions: rejected, because it wastes most samples and the agent has to learn the rules first.
- **Evidence:**
  - The tests confirm that every masked action decodes to a legal move, for both colors.
- **Consequences:**
  - nixpkgs doesn't include sb3-contrib, so it's packaged in `shell.nix` (D-002).
  - Without the mask, an illegal action ends the episode as a loss. That only happens with env checkers or plain PPO.

### D-002: Nix packaging and pinned nixpkgs
- **Date:** 2026-12-03
- **Status:** accepted
- **Context:**
  - Everything runs in `nix-shell`, with no imperative installs.
  - Training moves to a second machine.
  - sb3-contrib's version must match stable-baselines3's.
- **Decision:**
  - Build sb3-contrib 2.9.2 from its PyPI wheel to match stable-baselines3 2.9.2 in nixpkgs.
  - Pin nixpkgs to `f9a75f41be3a74eab55d3a7679d34ad6cc0da977` with a sha256 hash.
- **Alternatives considered:**
  - Unpinned `<nixpkgs>`: the other machine could get a different stable-baselines3, or have to compile torch from source.
- **Evidence:**
  - The pinned and unpinned shells produce the same derivation (`5kg77h2d…-nix-shell.drv`). *Measured.*
  - torch, SB3, gymnasium and tensorboard are all in cache.nixos.org. *Measured.*
- **Consequences:**
  - torch is CPU-only. CUDA would need unfree `torch-bin`, which isn't worth it (D-009).

### D-003: Action encoding and canonical perspective
- **Date:** 2026-12-03
- **Status:** accepted
- **Context:**
  - One network should be able to play both colors.
- **Decision:**
  - Actions: 12 pawn offsets (4 steps, 4 straight jumps, 4 diagonal jumps) plus 64 horizontal and 64 vertical wall anchors, 140 in total.
  - The board is mirrored vertically for black, so the agent's goal is always "up".
- **Alternatives considered:**
  - Target-cell actions (81): mostly invalid.
  - Separate networks per color: half the training data each.
- **Evidence:**
  - Round-trip and mirroring tests pass.
- **Consequences:**
  - Self-play snapshots can play either side.

### D-004: Reward: win/loss plus path-difference shaping
- **Date:** 2026-12-03
- **Status:** accepted (D-018 proposes fading the shaping out)
- **Context:**
  - Win/loss alone is a sparse signal, and games last about 30 agent moves.
- **Decision:**
  - +1 for a win, −1 for a loss, 0 when truncated at 200 plies.
  - Plus `--shaping 0.05` × the change in (opponent's path length − own path length) per step.
- **Alternatives considered:**
  - Sparse reward only (`--shaping 0`): slower to get started.
- **Evidence:**
  - None isolated. Run 1's reward rose from −0.71 to 0.91.
- **Consequences:**
  - The shaping term is minimax's own evaluation function, so it can pull PPO toward copying minimax's heuristic. Worth noting in the report.

### D-005: Self-play with frozen snapshots
- **Date:** 2026-12-03
- **Status:** accepted
- **Context:**
  - The agent needs opponents that improve as it does.
- **Decision:**
  - Save a snapshot every 50k steps and keep the last 20.
  - The "self" opponent is the newest snapshot with probability 0.5, otherwise an older one, and samples its moves.
  - It falls back to random before the first snapshot exists.
- **Alternatives considered:**
  - Training only against scripted opponents: the agent overfits to them.
- **Evidence:**
  - `train_vs/self_win_rate` stayed around 0.77–0.89 in run 1.
  - That number doesn't measure progress, because the opponent improves too.

### D-006: Flat observation and MLP (run 1)
- **Date:** 2026-12-03
- **Status:** superseded by D-010
- **Decision:**
  - 294 inputs: pawn one-hots, wall one-hots, walls left, and both shortest-path lengths.
  - MLP with two hidden layers of 256.
- **Evidence:**
  - Run 1 never learned walls that block the opponent's path (see Run 1 notes).

### D-007: Evaluation without random openings (run 1)
- **Date:** 2026-12-03
- **Status:** superseded by D-012
- **Decision:**
  - Deterministic PPO against random, greedy and minimax depth 1, every 50k steps, 10 games.
- **Evidence:**
  - With both players deterministic, there are only 2 distinct games per opponent. Win rates against greedy and minimax could only be 0%, 50% or 100%.

### D-008: Fast wall legality and BFS distances
- **Date:** 2026-12-03
- **Status:** accepted
- **Context:**
  - The action mask checks about 128 walls every step. With A*, that dominated step time.
- **Decision:**
  - Only walls that cut an edge on someone's current shortest path need a path check.
  - Path existence and distance use a BFS directly on the graph bitmap (`Graph.distance_to_row`).
- **Evidence** (*measured*):
  - Environment speed went from 188 to 637 steps/s against random, and from 139 to 388 against greedy.
  - The result is identical to brute force in tests over random positions.
- **Consequences:**
  - Minimax also got faster, with the same results.

### D-009: Train on CPU, not GPU
- **Date:** 2026-12-03
- **Status:** accepted
- **Context:**
  - A machine with a better GPU (but an older i5) was available.
- **Decision:**
  - Train on CPU with many environments (`--device cpu`).
- **Alternatives considered:**
  - CUDA torch: the network is small, and time is spent simulating games, not on the network (see Run 2 notes).
- **Consequences:**
  - More cores help, a GPU doesn't.

### D-010: Board-plane observation and CNN
- **Date:** 2026-12-03
- **Status:** accepted (run 2)
- **Context:**
  - Run 1's flat input doesn't show where the opponent's route goes, and its MLP has no notion of where things are on the board.
- **Decision:**
  - Input: `(8, 9, 9)` planes for the two pawns, horizontal walls, vertical walls, each player's distance to goal from every square (/20), and the two walls-left counts.
  - Network: `QuoridorCNN` (a 3×3 convolution to 32 channels, 2 residual blocks, then fully connected to 256), with 256-unit policy and value heads.
  - The observation format is detected from the model's input shape, so run 1 models still load.
- **Alternatives considered:**
  - Keeping the MLP and adding features: it still has no notion of position on the board.
  - A bigger CNN: slower, and the network wasn't the bottleneck.
- **Evidence:**
  - Tests check the distance maps against BFS and black's mirroring.
  - Effect on learning: pending run 2 results.
- **Consequences:**
  - New runs can't reuse run 1 weights, because the input shape and network differ.

### D-011: Harder opponent mix with random moves
- **Date:** 2026-12-03
- **Status:** accepted (run 2)
- **Context:**
  - In run 1, weak opponents didn't punish wasted walls, and deterministic greedy let the agent memorise one line.
- **Decision:**
  - `--opponents self:0.4,greedy:0.2,minimax1:0.2,minimax2:0.2`.
  - `--scripted-epsilon 0.1`: greedy and minimax play a random move 10% of the time.
- **Alternatives considered:**
  - Adding minimax depth 3 to training: about 1 s per move, too slow for now (revisit as a curriculum, D-016).
- **Consequences:**
  - Training is slower: 195 against 350 steps/s, partly due to D-010.
  - `train_vs/` win rates against minimax are inflated by the random moves.
- **Evidence (2026-12-04):** worse than expected. Training win rates were about 95% against greedy and depth 1, but only 33–67% against the same opponents without blunders (Run 2 notes). The random moves hide PPO's wasted moves instead of just adding variety. D-022 proposes a replacement.

### D-012: Parallel evaluation with random openings
- **Date:** 2026-12-03
- **Status:** accepted (run 2)
- **Decision:**
  - Every 100k steps, 12 games each against greedy and minimax depths 1, 2 and 3.
  - The first 4 plies are random pawn moves (`--eval-opening-plies 4`), with the same opening for both colors.
  - Games run in a process pool while training is paused.
  - `best.zip` is chosen by the mean win rate.
- **Alternatives considered:**
  - D-007 (only 2 distinct games per opponent).
- **Evidence:**
  - 48 games, including minimax depth 3, took about 16 s. *Measured*, smoke test.

> **Correction (2026-12-05):** this evaluation is biased. Its games use `seed=i // 2`, so all 12 games come from the same **6 fixed openings** at every evaluation, and with deterministic play every evaluation replays the same 12 games. For run 3 it showed 17% against depth 3, while a 100-game arena with 100 different openings showed 54%. Treat `eval/` curves as a trend on a fixed test set, not as a win rate. Fix: give every evaluation and every game a different seed. **Fixed 2026-12-05** in `train.py`: `seed=self.num_timesteps * 1000 + i // 2`. Every evaluation now uses 6 new openings, still played once with each color. `ppo3b` gets the fix only if it was pulled before the run started.

### D-013: Run 2 hyperparameters
- **Date:** 2026-12-03
- **Status:** accepted (run 2)
- **Context:**
  - Run 1's entropy fell to −0.34 and the policy became nearly deterministic.
- **Decision:**
  - `--ent-coef 0.02`.
  - Learning rate decays linearly from 3e-4 to 3e-5.
  - `--n-steps 512`, `--batch-size 512`, `--n-epochs 5`, `--gamma 0.99`.
- **Evidence:**
  - Pending run 2.

### D-014: Size limit on the opponent model cache
- **Date:** 2026-12-03
- **Status:** accepted
- **Context:**
  - Each worker cached every snapshot it ever loaded. Over a long run that would grow by GBs across workers (*estimated*).
- **Decision:**
  - An LRU cache of 24 models per process, larger than the 20 snapshots kept.

### D-015: Wall-effect planes in the input
- **Date:** 2026-12-03
- **Status:** accepted (run 3, 2026-12-04). Implemented as `--obs walls`: shape (12, 9, 9), planes 8–11 hold the opponent's and own path increase per legal wall, /10, capped at 10. Computed with `Quoridor.wall_effects`.
- **Context:**
  - Both runs show poor wall placement.
- **Decision:**
  - Add input planes holding, for every wall anchor, how much the wall would lengthen the opponent's path and the agent's own path.
  - It's a one-move lookahead used as input only, never to choose moves, so it's still pure PPO.
- **Alternatives considered:**
  - Play-time search (D-019), which is not pure PPO.
  - Masking "useless" walls: that changes the rules the agent plays by, and a wall that's useless now can matter later.
- **Evidence (2026-12-04):** strongly motivated. 89% of run 2's walls don't lengthen the opponent's path (Run 2 notes), even with distance maps in the input.
- **Consequences:**
  - The input shape changes, so this needs a new run.
  - Steps may get slower. Measure before launching.

### D-016: Automatic curriculum
- **Date:** 2026-12-03
- **Status:** accepted in a simpler form (run 3, 2026-12-04). **Problem found (2026-12-04):** a promoted depth gets the same weight as the previous one. For depth 3 that made training about 12× slower, and it had to be lowered by hand to 0.1 (Run 3 notes). A fix is to give the new depth a small weight (e.g. 0.1), or one scaled by its cost. Opponent weights are not adapted. Instead, minimax(N+1) is added with the same weight once the training win rate against the deepest minimax N reaches `--curriculum-threshold 0.5` (over its last ≥100 games), up to depth 3. Reason: simpler, and it's the part that matters now that the random blunders are gone.
- **Decision:**
  - A callback gives more weight to the opponents the agent loses to most.
  - It adds minimax depth 3 once the win rate against depth 2 is above 50%.

### D-017: Left-right mirror augmentation
- **Date:** 2026-12-03
- **Status:** proposed (run 3)
- **Decision:**
  - Mirror the board left to right at random per episode. Quoridor is symmetric, so this doubles position variety almost for free.

### D-018: Fade out the shaping reward
- **Date:** 2026-12-03
- **Status:** proposed (run 3)
- **Decision:**
  - Reduce `--shaping` from 0.05 to 0 over the run, so the final policy optimises for winning rather than minimax's heuristic (see D-004).

### D-019: Play-time search with the value network ("PPO + search")
- **Date:** 2026-12-03
- **Status:** proposed
- **Decision:**
  - A shallow search that scores positions with PPO's value head, as a separate agent.
- **Alternatives considered:**
  - Search during training (AlphaZero-style): rejected, see D-021.
- **Consequences:**
  - No retraining needed.
  - In the report it must appear as a third agent, "PPO + search", not as PPO.

### D-020: Start from imitating minimax
- **Date:** 2026-12-03
- **Status:** accepted (2026-12-04). The user said: "as long as we keep PPO, I'm open to anything". It is implemented in `src/quoridor/imitate.py`:
  - `collect` records minimax self-play games (random openings, 5% unrecorded random moves).
  - `pretrain` trains on them, maximising the masked log-likelihood of minimax's move plus 0.5 × the error in predicting the discounted result.
  - `train.py --init-policy` loads the weights.
- **Decision:**
  - Supervised pre-training on minimax depth 2–3 games, then PPO fine-tuning.
- **Consequences:**
  - The most likely route to depth-3 strength.
  - The network learns from the opponent it's compared against, so it has to be reported as "PPO initialised from minimax".

### D-021: No search during training (AlphaZero)
- **Date:** 2026-12-03
- **Status:** rejected
- **Context:**
  - The user asked whether lookahead could be used from the start.
- **Decision:**
  - Not for PPO.
- **Reasons:**
  - PPO is on-policy: moves picked by a search invalidate its update.
  - MCTS-based training is a different algorithm. It would change the comparison to "minimax vs AlphaZero-style".
  - It's very slow on a 6-core CPU (*estimated*: a few thousand games per hour).

### D-022: Random openings instead of mid-game blunders in training
- **Date:** 2026-12-04
- **Status:** accepted (run 3): `--scripted-epsilon 0` and `--opening-plies 6` are now the defaults.
- **Context:**
  - D-011's random moves let PPO win without good play (Run 2 notes).
- **Decision:**
  - Set `--scripted-epsilon` to 0, or close to it.
  - Get variety from a few random opening pawn moves at the start of each training game instead, as the evaluation already does (D-012).
- **Alternatives considered:**
  - Keep the random moves but fade them out over training.
- **Consequences:**
  - Training games against minimax become much harder, so win rates will start near 0. Pair it with the curriculum (D-016), so the agent still gets winnable games.

### D-023: Fine-tune run 3 against more depth-3 games (`ppo3b`), within a fixed deadline
- **Date:** 2026-12-05
- **Status:** accepted
- **Context:**
  - Run 3's training win rate against depth 3 was still rising (0.04 → 0.35) when its budget ran out, with depth 3 at only 10% of its games.
  - The user has 2 nights left and has to commit to a result after the first.
- **Decision:**
  - A new run folder starting from `ppo3/final.zip` with `--init-policy`, so `ppo3` stays untouched as the fallback.
  - `--lr 1e-4` (lower, to refine rather than disrupt).
  - Opponents `self:0.3,greedy:0.05,minimax1:0.05,minimax2:0.3,minimax3:0.3`, with the curriculum off.
  - `--timesteps 600000`, sized so the learning-rate decay completes within one night at about 20 steps/s (*estimated*).
- **Alternatives considered:**
  - `--resume`: the learning-rate schedule would jump back up partway.
  - Imitation data from depth 3: collecting it is too slow for the deadline.
  - Play-time search (D-019): a different agent, and it doesn't improve PPO itself.
- **Consequences:**
  - Depth-3 opponents make training slow, so check the fps early and lower `--timesteps` if needed.
  - Choose between `ppo3` and `ppo3b` with an arena against depth 3.

## Corrections

> **Correction (2026-12-03):** I first said a 50% win rate against greedy is the baseline because white wins a pure race. That's wrong. In a straight race up the middle column, the pawn that steps next to the other gets jumped over, and that is white. So **black** wins a pure race. Arena logs had already shown minimax depth 1 losing to greedy as white and winning as black. Run 1's 50% means it found a winning line as white, not that it's just racing.

## Open questions
- Does run 3 beat minimax depth 2, and does the curriculum ever add depth 3?
- Would recording depth 3 games (much slower than depth 2) improve the imitation start?
- Does the assignment require PPO to beat minimax, or only a measured comparison? The user should check with their instructor.
