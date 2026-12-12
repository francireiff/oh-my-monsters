"""Historical heuristic simulator, retained separately for reproducibility."""

import random, collections, itertools, statistics
E = [(1, 2), (2, 3), (2, 4), (3, 4), (3, 5), (4, 5), (5, 6), (4, 7), (5, 8), (6, 9), (7, 8), (8, 9), (7, 10), (8, 11), (9, 11), (10, 11), (1, 12)]
E += [(7, 12)]
D = [[99] * 13 for _ in range(13)]
for i in range(1, 13):
    D[i][i] = 0
for a, b in E:
    D[a][b] = D[b][a] = 1
for k in range(1, 13):
    for i in range(1, 13):
        for j in range(1, 13):
            D[i][j] = min(D[i][j], D[i][k] + D[k][j])
old = [(1, 6), (2, 8), (3, 10), (4, 11), (1, 4, 8, 11), (2, 5, 7, 10), (3, 9), (1, 11), (4, 7), (5, 10), (2, 9), (6, 11), (5,), (8,), (1, 6, 10), (3, 7, 9)]
new = [(2, 6), (3, 10), (6, 11), (2, 5), (2, 5, 7, 8), (4, 5, 6, 8), (4, 8), (1, 3), (4, 9), (7, 9), (5, 7), (9, 10), (11,), (1,), (8, 10, 11), (1, 3, 4)]

def play(deck, seed):
    r = random.Random(seed)
    p = r.sample(range(1, 12), 2)
    en = [5, 5]
    v = [0] * 13
    demo = 0
    talks = 0
    for t in r.sample(range(1, 12), 3):
        v[t] += 1

    def remove(n):
        for _ in range(n):
            ts = [t for t in range(1, 12) if v[t]]
            if ts:
                v[max(ts, key=lambda t: (min((D[x][t] for x in p)), v[t]))] -= 1

    def move(i, t, s):
        p[i] = min((x for x in range(1, 13) if D[p[i]][x] <= s), key=lambda x: (D[x][t], x))

    def gain(i, n):
        en[i] = min(6, en[i] + n)
    for c, q in zip(r.sample(range(16), 8), r.sample(range(16), 8)):
        for t in deck[c]:
            v[t] += 1
        if c in (6, 7, 14):
            en = [max(0, x - 1) for x in en]
        speed = 1 if c in (10, 11) else 2
        extra = int(c in (8, 9))
        discount = int(q == 9)
        a = [3, 3]
        f = True
        val = True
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
                if not talked and p[0] == p[1] and (min(en) < 4):
                    opts.append((9 if min(en) <= 1 else 6, i, 'talk', 0))
                if p[i] == 12 and en[i] < 5:
                    opts.append((9 if en[i] <= 1 else 5, i, 'rest', 0))
                if en[i] <= 1 and (not (i == 0 and f)) and (p[i] != 12):
                    opts.append((6, i, 'move', 12))
                for t in range(1, 12):
                    if v[t] and t != p[i] and (en[i] >= cost):
                        steps = (D[p[i]][t] + speed - 1) // speed
                        opts.append((7 - steps + min(v[t], 3) * 0.2 + (1 if a[i] > steps else -2), i, 'move', t))
                if v[p[i]] and p[i] != 12:
                    opts.append((3, i, 'fila', 0))
                if en[i] < 4 and p[i] != 12:
                    opts.append((2, i, 'move', 12))
                opts.append((0, i, 'pass', 0))
            _, i, act, t = max(opts, key=lambda x: (x[0], r.random()))
            a[i] -= 1
            if act == 'demo':
                en[i] -= max(0, 1 + extra - discount - int(i == 0 and f))
                extra = discount = 0
                v[p[i]] -= 1
                demo += 1
                f = f and i != 0
            elif act == 'move':
                move(i, t, speed)
            elif act == 'talk':
                gain(0, 1)
                gain(1, 1)
                talked = True
                talks += 1
            elif act == 'rest':
                gain(i, 2)
            elif act == 'fila':
                v[p[i]] -= 1
            if val and p[1] != 12 and v[p[1]] and (v[p[1]] >= 2 or en[1] == 0 or (a[1] == 0 and sum(v) >= 6)):
                v[p[1]] -= 1
                val = False
        if q == 11 and p[0] == p[1]:
            gain(0, 2)
            gain(1, 2)
        if sum(v) >= 8:
            return (-1, talks)
    return (demo if min(en) > 0 else -1, talks)
if __name__ == '__main__':
    for name, deck in [('old', old), ('new', new)]:
        out = [play(deck, i) for i in range(3000)]
        print(name, collections.Counter((t for card in deck for t in card)), [round(statistics.mean((D[a][b] for card in deck if len(card) == n for a, b in itertools.combinations(card, 2))), 3) for n in (2, 3, 4)], [(k, sum((x >= k for x, y in out)) / len(out)) for k in (12, 13, 14)], 'talk', statistics.mean((y for x, y in out)))
    print(collections.Counter((D[a][b] for a, b in itertools.combinations(range(1, 12), 2))))
