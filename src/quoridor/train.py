from __future__ import annotations

import argparse
import functools
import multiprocessing
import os
from collections import defaultdict, deque

import numpy as np

def _limit_torch_threads() -> None:
    import torch
    torch.set_num_threads(1)


def make_env(rank: int, args: argparse.Namespace, snapshot_dir: str):
    _limit_torch_threads()

    from quoridor.env import QuoridorEnv
    return QuoridorEnv(
        opponents=args.opponents,
        snapshot_dir=snapshot_dir,
        latest_snapshot_prob=args.latest_snapshot_prob,
        shaping=args.shaping,
        max_plies=args.max_plies,
        seed=args.seed + rank,
        obs_mode=args.obs,
        scripted_epsilon=args.scripted_epsilon,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="ppo", help="run name; output goes to <models-dir>/<run>/")
    p.add_argument("--models-dir", default="models")
    p.add_argument("--timesteps", type=int, default=5_000_000, help="agent steps to train for")
    p.add_argument("--envs", type=int, default=min(6, os.cpu_count() or 1),
                   help="parallel environments (processes); also used for parallel evaluation")
    p.add_argument("--resume", metavar="ZIP", help="continue training from a saved model")
    p.add_argument("--seed", type=int, default=0)

    g = p.add_argument_group("environment")
    g.add_argument("--opponents", default="self:0.4,greedy:0.2,minimax1:0.2,minimax2:0.2",
                   help="weighted opponent mix: self, greedy, random, minimaxN (default: %(default)s)")
    g.add_argument("--latest-snapshot-prob", type=float, default=0.5,
                   help="self-play: chance to face the newest snapshot rather than an older one")
    g.add_argument("--scripted-epsilon", type=float, default=0.1,
                   help="chance greedy/minimax opponents play a random move (prevents memorising one line)")
    g.add_argument("--shaping", type=float, default=0.05,
                   help="reward per step gained in (opponent path - own path); 0 = only win/loss")
    g.add_argument("--max-plies", type=int, default=200, help="truncate games after this many plies")

    g = p.add_argument_group("network")
    g.add_argument("--obs", choices=["planes", "flat"], default="planes",
                   help="planes = board-shaped input + CNN (default); flat = run 1 format + MLP. "
                        "Ignored with --resume (taken from the model)")
    g.add_argument("--cnn-channels", type=int, default=32)
    g.add_argument("--cnn-blocks", type=int, default=2, help="residual blocks in the CNN")
    g.add_argument("--net-arch", default=None,
                   help="hidden layers after the features (default: 256 for planes, 256,256 for flat)")

    g = p.add_argument_group("PPO")
    g.add_argument("--lr", type=float, default=3e-4, help="initial learning rate")
    g.add_argument("--lr-final", type=float, default=0.1,
                   help="learning rate at the end, as a fraction of --lr (linear decay)")
    g.add_argument("--n-steps", type=int, default=512, help="rollout length per environment")
    g.add_argument("--batch-size", type=int, default=512)
    g.add_argument("--n-epochs", type=int, default=5)
    g.add_argument("--gamma", type=float, default=0.99)
    g.add_argument("--ent-coef", type=float, default=0.02)
    g.add_argument("--device", default="cpu", help="cpu is usually fastest for this small network")

    g = p.add_argument_group("saving / evaluation (in agent steps)")
    g.add_argument("--snapshot-every", type=int, default=50_000, help="save a self-play opponent snapshot")
    g.add_argument("--keep-snapshots", type=int, default=20, help="how many snapshots to keep")
    g.add_argument("--checkpoint-every", type=int, default=250_000)
    g.add_argument("--eval-every", type=int, default=100_000)
    g.add_argument("--eval-games", type=int, default=12, help="games per eval opponent (half as each color)")
    g.add_argument("--eval-opening-plies", type=int, default=4,
                   help="random pawn moves at the start of each eval game, for variety")
    g.add_argument("--eval-opponents", default="greedy,minimax1,minimax2,minimax3",
                   help="comma-separated: random, greedy, minimaxN")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.save_util import load_from_zip_file
    from stable_baselines3.common.utils import get_linear_fn
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

    from quoridor.env import OBS_SIZE, parse_opponents
    from quoridor.nets import QuoridorCNN
    from quoridor.players import MatchTask, PlayerSpec, play_specs

    _ = parse_opponents(args.opponents)  # fail early on typos
    eval_opponents = [o.strip() for o in args.eval_opponents.split(",") if o.strip()]

    if args.resume:
        data, _, _ = load_from_zip_file(args.resume, device="cpu")
        args.obs = "flat" if tuple(data["observation_space"].shape) == (OBS_SIZE,) else "planes"

    run_dir = os.path.join(args.models_dir, args.run)
    snapshot_dir = os.path.join(run_dir, "snapshots")
    eval_dir = os.path.join(run_dir, "eval")
    os.makedirs(snapshot_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    env_fns = [functools.partial(make_env, i, args, snapshot_dir) for i in range(args.envs)]
    vec_env = SubprocVecEnv(env_fns) if args.envs > 1 else DummyVecEnv(env_fns)
    vec_env = VecMonitor(vec_env)

    eval_pool = multiprocessing.Pool(args.envs, initializer=_limit_torch_threads)

    if args.resume:
        model = MaskablePPO.load(args.resume, env=vec_env, device=args.device,
                                 tensorboard_log=os.path.join(run_dir, "tb"))
        print(f"resumed from {args.resume} ({args.obs} observations) at {model.num_timesteps} steps")
    else:
        if args.obs == "planes":
            hidden = [int(x) for x in (args.net_arch or "256").split(",")]
            policy_kwargs = {
                "features_extractor_class": QuoridorCNN,
                "features_extractor_kwargs": {"channels": args.cnn_channels, "blocks": args.cnn_blocks},
                "net_arch": {"pi": hidden, "vf": hidden},
            }
        else:
            policy_kwargs = {"net_arch": [int(x) for x in (args.net_arch or "256,256").split(",")]}

        model = MaskablePPO(
            "MlpPolicy",
            vec_env,
            learning_rate=get_linear_fn(args.lr, args.lr * args.lr_final, 1.0),
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            ent_coef=args.ent_coef,
            policy_kwargs=policy_kwargs,
            tensorboard_log=os.path.join(run_dir, "tb"),
            seed=args.seed,
            device=args.device,
            verbose=1,
        )

    n_params = sum(p.numel() for p in model.policy.parameters())
    print(f"{args.obs} observations, {n_params:,} parameters, {args.envs} environments")

    class OutcomeLogger(BaseCallback):
        def __init__(self):
            super().__init__()
            self.outcomes: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=200))

        def _on_step(self) -> bool:
            for info in self.locals["infos"]:
                if "outcome" in info:
                    self.outcomes[info["opponent"]].append(info["outcome"])
            return True

        def _on_rollout_end(self) -> None:
            for opp, results in self.outcomes.items():
                r = np.array(results)
                self.logger.record(f"train_vs/{opp}_win_rate", float((r > 0).mean()))
                self.logger.record(f"train_vs/{opp}_truncated", float((r == 0).mean()))

    class SnapshotCallback(BaseCallback):
        def __init__(self, every: int, keep: int):
            super().__init__()
            self.every, self.keep, self.last = every, keep, -every

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last >= self.every:
                self.last = self.num_timesteps
                self.model.save(os.path.join(snapshot_dir, f"step_{self.num_timesteps:010d}.zip"))
                snaps = sorted(f for f in os.listdir(snapshot_dir) if f.endswith(".zip"))
                for old in snaps[:-self.keep]:
                    os.remove(os.path.join(snapshot_dir, old))
            return True

    def opponent_spec(name: str) -> PlayerSpec:
        if name.startswith("minimax"):
            return PlayerSpec("minimax", depth=int(name[7:] or 1))
        return PlayerSpec(name)

    class EvalCallback(BaseCallback):
        def __init__(self, every: int, games: int, opponents: list[str]):
            super().__init__()
            self.every, self.games, self.opponents = every, games, opponents
            self.last = 0
            self.best = -1.0

        def _on_step(self) -> bool:
            if self.num_timesteps - self.last < self.every:
                return True
            self.last = self.num_timesteps

            path = os.path.join(eval_dir, f"eval_{self.num_timesteps:010d}.zip")
            self.model.save(path)
            me = PlayerSpec("ppo", model=path, deterministic=True)

            tasks: list[MatchTask] = []
            for name in self.opponents:
                opp = opponent_spec(name)
                for i in range(self.games):
                    specs = (me, opp) if i % 2 == 0 else (opp, me)
                    tasks.append(MatchTask(specs, args.max_plies, args.eval_opening_plies, seed=i // 2))
            records = eval_pool.map(play_specs, tasks)

            rates = []
            for k, name in enumerate(self.opponents):
                chunk = records[k * self.games:(k + 1) * self.games]
                wins = sum(rec.winner == i % 2 for i, rec in enumerate(chunk))
                rate = wins / self.games
                rates.append(rate)
                self.logger.record(f"eval/win_rate_{name}", rate)

            for f in os.listdir(eval_dir):
                if os.path.join(eval_dir, f) != path:
                    os.remove(os.path.join(eval_dir, f))

            mean = float(np.mean(rates))
            self.logger.record("eval/win_rate_mean", mean)
            summary = ", ".join(f"{n}={r:.0%}" for n, r in zip(self.opponents, rates))
            print(f"[eval @ {self.num_timesteps}] {summary}")
            if mean >= self.best:
                self.best = mean
                self.model.save(os.path.join(run_dir, "best.zip"))
                print(f"[eval] new best ({mean:.0%}) -> {run_dir}/best.zip")
            return True

    callbacks = CallbackList([
        OutcomeLogger(),
        SnapshotCallback(args.snapshot_every, args.keep_snapshots),
        CheckpointCallback(max(args.checkpoint_every // args.envs, 1), os.path.join(run_dir, "checkpoints"), "ppo"),
        EvalCallback(args.eval_every, args.eval_games, eval_opponents),
    ])

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            tb_log_name="ppo",
            reset_num_timesteps=not args.resume,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\ninterrupted, saving...")
    finally:
        model.save(os.path.join(run_dir, "final.zip"))
        print(f"saved {run_dir}/final.zip")
        eval_pool.terminate()
        vec_env.close()


if __name__ == "__main__":
    main()
