"""Independent policy evaluation and Wilson confidence intervals.
The energy metric is the mean per character, not the combined total."""

import math, random
import numpy as np
import torch
from .game import Game

def evaluate(net, config, deck, device, n, seed, policy='greedy'):
    rng = random.Random(seed)
    games = [Game(config, deck) for _ in range(n)]
    obs = [g.reset(rng.randrange(2 ** 62)) for g in games]
    active = list(range(n))
    net.eval()
    with torch.no_grad():
        while active:
            x = torch.tensor(np.stack([obs[j] for j in active]), device=device)
            m = torch.tensor(np.stack([games[j].mask() for j in active]), device=device)
            d, _ = net(x, m)
            acts = (d.probs.argmax(1) if policy == 'greedy' else d.sample()).cpu().tolist()
            nxt = []
            for j, a in zip(active, acts):
                obs[j], _, done = games[j].step(a)
                if not done:
                    nxt.append(j)
            active = nxt
    net.train()
    wins = sum((g.reason == 'win' for g in games))
    p = wins / n
    z = 1.96
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    out = dict(wins=wins, n=n, win_rate=p, ci_low=max(0, center - half), ci_high=min(1, center + half), demo=np.mean([g.demo for g in games]), energy=np.mean([sum(g.e) / 2 for g in games]))
    for k in games[0].stats:
        out[k] = np.mean([g.stats[k] for g in games])
    for k in ['crowd', 'energy', 'demo']:
        out['loss_' + k] = sum((g.reason == k for g in games))
    return out
