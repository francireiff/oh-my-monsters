"""Historical heuristic simulator, retained separately for reproducibility."""

import random, statistics, collections
from simulazione import D, new, old

def play(deck, seed, noise=0, social=0):
    r = random.Random(seed)
    p = r.sample(range(1, 12), 2)
    en = [5, 5]
    v = [0] * 13
    demo = talks = moves = rests = 0
    for t in r.sample(range(1, 12), 3):
        v[t] += 1

    def gain(i, n):
        en[i] = min(6, en[i] + n)

    def remove(n):
        for _ in range(n):
            ts = [t for t in range(1, 12) if v[t]]
            if ts:
                v[max(ts, key=lambda t: (min((D[x][t] for x in p)), v[t]))] -= 1

    def move(i, t, s):
        p[i] = min((x for x in range(1, 13) if D[p[i]][x] <= s), key=lambda x: (D[x][t], x))
    for rnd, (c, q) in enumerate(zip(r.sample(range(16), 8), r.sample(range(16), 8)), 1):
        for t in deck[c]:
            v[t] += 1
        if c in (6, 7, 14):
            en = [max(0, x - 1) for x in en]
        speed = 1 if c in (10, 11) else 2
        extra = int(c in (8, 9))
        discount = int(q == 9)
        a = [3, 3]
        f = val = True
        talked = False
        if q == 0 and sum(v):
            remove(1)
            demo += 1
        if q in (1, 4, 5, 10, 15):
            for i in (0, 1):
                gain(i, {1: 2, 5: 3}.get(q, 1))
        if q == 2:
            remove(2)
        if q in (3, 13):
            gain(min(range(2), key=lambda i: en[i]), 2)
        if q in (6, 14):
            a[min(range(2), key=lambda i: en[i])] += 1
        if q == 7:
            p[1] = p[0]
        if q == 8:
            remove(1)
        if q == 12:
            for i in (0, 1):
                ts = [t for t in range(1, 12) if v[t]]
                if ts:
                    move(i, min(ts, key=lambda t: D[p[i]][t]), speed)
        while sum(a):
            opts = []
            for i in (0, 1):
                if not a[i]:
                    continue
                cost = max(0, 1 + extra - discount - int(i == 0 and f))
                if v[p[i]] and p[i] != 12 and (en[i] >= cost):
                    opts.append((10, i, 'demo', p[i]))
                if not talked and p[0] == p[1] and (min(en) < 6):
                    opts.append(((9 if min(en) <= 1 else 6) + social, i, 'talk', 0))
                if p[i] == 12 and en[i] < 6:
                    opts.append((9 if en[i] <= 1 else 5, i, 'rest', 0))
                if en[i] <= 1 and (not (i == 0 and f)) and (p[i] != 12):
                    opts.append((6, i, 'move', 12))
                for t in range(1, 12):
                    if v[t] and t != p[i] and (en[i] >= cost):
                        steps = (D[p[i]][t] + speed - 1) // speed
                        opts.append((7 - steps + min(v[t], 3) * 0.2 + (1 if a[i] > steps else -2), i, 'move', t))
                if not talked and social and (p[i] != p[1 - i]) and (min(en) < 4):
                    opts.append((4 + social - D[p[i]][p[1 - i]] * 0.4, i, 'move', p[1 - i]))
                if v[p[i]] and p[i] != 12:
                    opts.append((3, i, 'fila', 0))
                if en[i] < 4 and p[i] != 12:
                    opts.append((2, i, 'move', 12))
                opts.append((0, i, 'pass', 0))
            _, i, act, t = max(opts, key=lambda x: x[0] + r.uniform(-noise, noise) + r.random() * 0.001)
            a[i] -= 1
            if act == 'demo':
                en[i] -= max(0, 1 + extra - discount - int(i == 0 and f))
                extra = discount = 0
                v[p[i]] -= 1
                demo += 1
                f = f and i != 0
            elif act == 'move':
                move(i, t, speed)
                moves += 1
            elif act == 'talk':
                gain(0, 1)
                gain(1, 1)
                talked = True
                talks += 1
            elif act == 'rest':
                gain(i, 2)
                rests += 1
            elif act == 'fila':
                v[p[i]] -= 1
            if val and p[1] != 12 and v[p[1]] and (v[p[1]] >= 2 or en[1] == 0 or (a[1] == 0 and sum(v) >= 6)):
                v[p[1]] -= 1
                val = False
        if q == 11 and p[0] == p[1]:
            gain(0, 2)
            gain(1, 2)
        if sum(v) >= 8:
            return (demo, 'crowd', talks, moves, rests)
    return (demo, 'energy' if min(en) == 0 else 'ok', talks, moves, rests)
if __name__ == '__main__':
    for name, noise, social in [('greedy', 0, 0), ('imperfect', 2, 0), ('social', 1, 3), ('very imperfect', 4, 0)]:
        out = [play(new, i, noise, social) for i in range(1500)]
        print(name, 'wins', [round(100 * sum((s == 'ok' and d >= k for d, s, *_ in out)) / len(out), 2) for k in (12, 13, 14)], 'ends', dict(collections.Counter((s for d, s, *_ in out))), 'means', [round(statistics.mean((x[j] for x in out)), 2) for j in (0, 2, 3, 4)], flush=True)
