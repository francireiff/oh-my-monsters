"""Historical PPO implementation, preserving rollout order and hyperparameters.
Validation and test use fixed, distinct seed streams; budgets can overshoot by a rollout."""

import argparse, csv, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .game import Game, EDGES, NEW, OLD, CONFIGS
from .model import Net
from .evaluation import evaluate

def train(args, config, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(args.device)
    rng = random.Random(seed)
    envs = [Game(config, args.deck, args.shaping) for _ in range(args.envs)]
    obs = [g.reset(rng.randrange(2 ** 62)) for g in envs]
    net = Net(len(obs[0])).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=0.0003)
    root = Path(args.out) / f'{config}_{args.deck}_seed{seed}'
    root.mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(json.dumps(dict(vars(args), config=config, seed=seed, edges=EDGES, deck_cards=NEW if args.deck == 'new' else OLD), indent=2))
    ep = steps = 0
    next_eval = args.eval_every
    start = time.time()
    rows = []

    def record(final=False):
        # Fixed development and held-out seed streams, as in the original runs.
        result = evaluate(net, config, args.deck, device, args.test_games if final else args.eval_games, 900000001 if final else 800000001)
        row = dict(episodes=ep, steps=steps, seconds=round(time.time() - start, 1), **result)
        print(config, seed, 'TEST' if final else 'VAL', ep, f"win={result['win_rate']:.3%}", flush=True)
        if final:
            (root / 'test.json').write_text(json.dumps(row, indent=2))
            return
        rows.append(row)
        with (root / 'learning.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            w.writeheader()
            w.writerows(rows)
        torch.save(net.state_dict(), root / 'model.pt')
    record()
    while ep < args.episodes:
        X = []
        M = []
        AC = []
        LP = []
        V = []
        R = []
        DONE = []
        for _ in range(args.rollout):
            x = torch.tensor(np.stack(obs), device=device)
            m = torch.tensor(np.stack([g.mask() for g in envs]), device=device)
            with torch.no_grad():
                d, v = net(x, m)
                a = d.sample()
                lp = d.log_prob(a)
            rewards = []
            dones = []
            for i, act in enumerate(a.cpu().tolist()):
                obs[i], r, done = envs[i].step(act)
                rewards.append(r)
                dones.append(done)
                if done:
                    ep += 1
                    obs[i] = envs[i].reset(rng.randrange(2 ** 62))
            X.append(x)
            M.append(m)
            AC.append(a)
            LP.append(lp)
            V.append(v)
            R.append(torch.tensor(rewards, device=device))
            DONE.append(torch.tensor(dones, device=device))
            steps += args.envs
        with torch.no_grad():
            _, last = net(torch.tensor(np.stack(obs), device=device), torch.tensor(np.stack([g.mask() for g in envs]), device=device))
        # Generalized advantage estimation, with terminal transitions masked.
        adv = []
        gae = torch.zeros(args.envs, device=device)
        for t in reversed(range(len(R))):
            cont = (~DONE[t]).float()
            nv = last if t == len(R) - 1 else V[t + 1]
            delta = R[t] + args.gamma * nv * cont - V[t]
            gae = delta + args.gamma * 0.95 * cont * gae
            adv.append(gae)
        adv = torch.stack(adv[::-1]).flatten()
        val = torch.stack(V).flatten()
        ret = adv + val
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-08)
        x = torch.cat(X)
        m = torch.cat(M)
        a = torch.cat(AC)
        lp = torch.cat(LP)
        # PPO clipped policy objective, value regression and entropy bonus.
        for _ in range(4):
            for ids in torch.randperm(len(a), device=device).split(256):
                d, v = net(x[ids], m[ids])
                ratio = (d.log_prob(a[ids]) - lp[ids]).exp()
                loss = -torch.minimum(ratio * adv[ids], ratio.clamp(0.8, 1.2) * adv[ids]).mean() + 0.5 * (v - ret[ids]).square().mean() - 0.01 * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if ep >= next_eval or ep >= args.episodes:
            record()
            next_eval = (ep // args.eval_every + 1) * args.eval_every
    record(True)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--configs', nargs='+', choices=CONFIGS, default=['current'])
    p.add_argument('--seeds', nargs='+', type=int, default=[1])
    p.add_argument('--episodes', type=int, default=20000)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--eval-games', type=int, default=1000)
    p.add_argument('--test-games', type=int, default=2000)
    p.add_argument('--envs', type=int, default=16)
    p.add_argument('--rollout', type=int, default=128)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--deck', choices=['old', 'new'], default='new')
    p.add_argument('--gamma', type=float, default=1.0)
    p.add_argument('--shaping', type=float, default=0.0)
    p.add_argument('--out', default='results')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    for c in a.configs:
        for s in a.seeds:
            train(a, c, s)
if __name__ == '__main__':
    main()
