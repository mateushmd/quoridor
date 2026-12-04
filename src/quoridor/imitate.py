from __future__ import annotations

import argparse
import os
import random
import time

import numpy as np

from quoridor import ai
from quoridor.env import (
    N_ACTIONS, N_PAWN, WALLS_SHAPE, encode_action, encode_wall_planes, legal_action_mask, random_action,
)
from quoridor.game import Quoridor, Result

OBS_SCALE = 20


def collect_games(task: tuple[int, int, int, int, float, int, float]) -> dict[str, np.ndarray]:
    seed, n_games, depth, opening_plies, epsilon, max_plies, gamma = task
    import torch
    torch.set_num_threads(1)
    rng = random.Random(seed)

    obs_l, mask_l, act_l, val_l = [], [], [], []
    for _ in range(n_games):
        game = Quoridor()
        for _ in range(rng.randint(0, opening_plies)):
            _ = game.move(rng.randrange(len(game.legal_moves_view())))

        samples: list[tuple[int, int]] = []
        g_obs, g_mask, g_act = [], [], []
        while game.get_state() == Result.PLAYING and game.get_ply() < max_plies:
            p = game.get_turn()
            if rng.random() < epsilon:
                _ = ai.apply_action(game, random_action(game, rng, move_prob=0.7))
                continue
            mask = legal_action_mask(game)
            obs = encode_wall_planes(game, p, mask)
            action = ai.best_action(game, depth)
            assert action is not None
            g_obs.append(np.round(obs * OBS_SCALE).astype(np.uint8))
            g_mask.append(np.packbits(mask))
            g_act.append(encode_action(game, action))
            samples.append((len(g_obs) - 1, p))
            _ = ai.apply_action(game, action)

        state = game.get_state()
        winner = None if state == Result.PLAYING else (0 if state == Result.WHITE else 1)
        remaining = [0, 0]
        values = [0.0] * len(samples)
        for k in range(len(samples) - 1, -1, -1):
            _, p = samples[k]
            z = 0.0 if winner is None else (1.0 if winner == p else -1.0)
            values[k] = z * gamma ** remaining[p]
            remaining[p] += 1

        obs_l += g_obs
        mask_l += g_mask
        act_l += g_act
        val_l += values

    return {
        "obs": np.array(obs_l, dtype=np.uint8).reshape(-1, *WALLS_SHAPE),
        "mask": np.array(mask_l, dtype=np.uint8).reshape(-1, (N_ACTIONS + 7) // 8),
        "action": np.array(act_l, dtype=np.int16),
        "value": np.array(val_l, dtype=np.float32),
    }


def cmd_collect(args: argparse.Namespace) -> None:
    import multiprocessing

    chunk = 10
    tasks = [(args.seed * 1_000_003 + i, min(chunk, args.games - i), args.depth, args.opening_plies,
              args.epsilon, args.max_plies, args.gamma) for i in range(0, args.games, chunk)]
    from tqdm import tqdm

    parts: list[dict[str, np.ndarray]] = []
    positions = 0
    print(f"starting {args.jobs} workers...", flush=True)
    with multiprocessing.Pool(args.jobs) as pool, tqdm(total=args.games, unit="game", smoothing=0.05) as bar:
        for part in pool.imap_unordered(collect_games, tasks, chunksize=1):
            parts.append(part)
            positions += len(part["action"])
            bar.update(min(chunk, args.games - bar.n))
            bar.set_postfix(positions=positions)

    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **data)
    walls = float((data["action"] >= N_PAWN).mean())
    print(f"saved {len(data['action'])} positions to {args.out} ({walls:.1%} of minimax moves are walls)")


def cmd_pretrain(args: argparse.Namespace) -> None:
    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from quoridor.env import QuoridorEnv
    from quoridor.train import policy_kwargs_for

    torch.set_num_threads(os.cpu_count() or 1)
    torch.manual_seed(args.seed)

    parts = [np.load(path) for path in args.data]
    obs = np.concatenate([p["obs"] for p in parts])
    masks = np.concatenate([p["mask"] for p in parts])
    actions = np.concatenate([p["action"] for p in parts]).astype(np.int64)
    values = np.concatenate([p["value"] for p in parts])
    n = len(actions)
    print(f"{n} positions from {len(args.data)} file(s); {float((actions >= N_PAWN).mean()):.1%} walls")

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n)
    n_val = max(1, int(n * args.val_fraction))
    val_idx, train_idx = order[:n_val], order[n_val:]

    env = DummyVecEnv([lambda: QuoridorEnv(obs_mode="walls")])
    model = MaskablePPO("MlpPolicy", env, device="cpu",
                        policy_kwargs=policy_kwargs_for("walls", args.cnn_channels, args.cnn_blocks, args.net_arch))
    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    def batch(idx: np.ndarray):
        o = torch.as_tensor(obs[idx], dtype=torch.float32) / OBS_SCALE
        m = torch.as_tensor(np.unpackbits(masks[idx], axis=1)[:, :N_ACTIONS].astype(bool))
        return o, m, torch.as_tensor(actions[idx]), torch.as_tensor(values[idx])

    def evaluate() -> tuple[float, float, float]:
        policy.eval()
        correct = wall_correct = walls = 0
        v_err = 0.0
        with torch.no_grad():
            for i in range(0, n_val, 4096):
                o, m, a, z = batch(val_idx[i:i + 4096])
                dist = policy.get_distribution(o, action_masks=m.numpy())
                pred = dist.distribution.probs.argmax(dim=1)
                correct += int((pred == a).sum())
                is_wall = a >= N_PAWN
                walls += int(is_wall.sum())
                wall_correct += int(((pred == a) & is_wall).sum())
                v = policy.predict_values(o).squeeze(-1)
                v_err += float(((v - z) ** 2).sum())
        policy.train()
        return correct / n_val, wall_correct / max(walls, 1), v_err / n_val

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    best_acc = -1.0
    from tqdm import tqdm

    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(train_idx)
        total = 0.0
        start = time.time()
        for i in tqdm(range(0, len(perm), args.batch_size), desc=f"epoch {epoch}/{args.epochs}", unit="batch", leave=False):
            o, m, a, z = batch(perm[i:i + args.batch_size])
            v, log_prob, _ = policy.evaluate_actions(o, a, action_masks=m.numpy())
            loss = -log_prob.mean() + args.vf_coef * ((v.squeeze(-1) - z) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            total += loss.item() * len(a)
        acc, wall_acc, v_mse = evaluate()
        print(f"epoch {epoch}: loss {total / len(perm):.3f} | val: same move as minimax {acc:.1%} "
              f"(walls {wall_acc:.1%}), value MSE {v_mse:.3f} | {time.time() - start:.0f}s", flush=True)
        if acc > best_acc:
            best_acc = acc
            model.save(args.out)
    print(f"saved best epoch ({best_acc:.1%} agreement with minimax) to {args.out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="record minimax self-play games")
    c.add_argument("--depth", type=int, default=2)
    c.add_argument("--games", type=int, default=20000)
    c.add_argument("--out", default="data/minimax_d2.npz")
    c.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    c.add_argument("--opening-plies", type=int, default=8, help="0..N random pawn moves at the start of each game")
    c.add_argument("--epsilon", type=float, default=0.05,
                   help="chance of a random (unrecorded) move, so the data covers more positions")
    c.add_argument("--max-plies", type=int, default=200)
    c.add_argument("--gamma", type=float, default=0.99, help="discount for the value target (match PPO's)")
    c.add_argument("--seed", type=int, default=0)

    t = sub.add_parser("pretrain", help="train the PPO network on recorded games")
    t.add_argument("--data", nargs="+", required=True, help="one or more .npz files from 'collect'")
    t.add_argument("--out", default="models/imitation/imitation.zip")
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch-size", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--vf-coef", type=float, default=0.5)
    t.add_argument("--val-fraction", type=float, default=0.05)
    t.add_argument("--cnn-channels", type=int, default=32)
    t.add_argument("--cnn-blocks", type=int, default=2)
    t.add_argument("--net-arch", default=None)
    t.add_argument("--seed", type=int, default=0)

    args = p.parse_args()
    cmd_collect(args) if args.cmd == "collect" else cmd_pretrain(args)


if __name__ == "__main__":
    main()
