"""Deterministic rules and seeded card draws for the historical game model.
Action indices and observation order are part of the checkpoint format."""

import random
import numpy as np
EDGES = [(1, 2), (2, 3), (2, 4), (3, 4), (3, 5), (4, 5), (5, 6), (4, 7), (5, 8), (6, 9), (7, 8), (8, 9), (7, 10), (8, 11), (9, 11), (10, 11), (1, 12), (7, 12)]
OLD = [(1, 6), (2, 8), (3, 10), (4, 11), (1, 4, 8, 11), (2, 5, 7, 10), (3, 9), (1, 11), (4, 7), (5, 10), (2, 9), (6, 11), (5,), (8,), (1, 6, 10), (3, 7, 9)]
NEW = [(2, 6), (3, 10), (6, 11), (2, 5), (2, 5, 7, 8), (4, 5, 6, 8), (4, 8), (1, 3), (4, 9), (7, 9), (5, 7), (9, 10), (11,), (1,), (8, 10, 11), (1, 3, 4)]

# All-pairs shortest paths (Floyd–Warshall). Node 0 is unused.
D = np.full((13, 13), 99, dtype=int)
for i in range(13):
    D[i, i] = 0
for a, b in EDGES:
    D[a, b] = D[b, a] = 1
for k in range(1, 13):
    D = np.minimum(D, D[:, k, None] + D[None, k, :])

# Keep this action ordering stable: saved policy weights use these indices.
A = [('end', 0, 0), ('skip', 0, 0)]
for i in range(2):
    for t in range(1, 13):
        A.append(('move', i, t))
    for op in ('demo', 'discount_demo', 'queue', 'rest', 'talk', 'pass', 'choose', 'teleport', 'free_move'):
        if op == 'free_move':
            for t in range(1, 13):
                A.append((op, i, t))
        else:
            A.append((op, i, 0))
A += [('free_queue', 1, 0)] + [('remove', 0, t) for t in range(1, 12)]
IDX = {a: i for i, a in enumerate(A)}

# Each tuple: required demonstrations, crowd threshold, initial energy.
CONFIGS = {'very_easy': (10, 9, 6), 'relax': (12, 8, 5), 'current': (14, 8, 5), 'hard': (16, 7, 5), 'very_hard': (18, 6, 4)}
PHASES = ['actions', 'remove', 'energy', 'extra', 'teleport', 'free0', 'free1']


class Game:
    """Mutable game state for one episode, with seeded setup and card draws."""

    def __init__(self, config='current', deck='new', shaping=0):
        self.target, self.limit, self.initial = CONFIGS[config]
        self.deck = NEW if deck == 'new' else OLD
        self.shaping = shaping

    def reset(self, seed):
        r = random.Random(seed)
        self.p = r.sample(range(1, 12), 2)
        self.e = [self.initial] * 2
        self.v = [0] * 13
        for t in r.sample(range(1, 12), 3):
            self.v[t] = 1
        self.cs = r.sample(range(16), 8)
        self.ps = r.sample(range(16), 8)
        self.seenc = set()
        self.seenp = set()
        self.r = 0
        self.demo = 0
        self.done = False
        self.reason = ''
        self.stats = dict(talk=0, rest=0, move=0, francesco=0, valeria=0, shared_steps=0)
        self.start_round()
        return self.obs()

    def gain(self, i, n):
        self.e[i] = min(6, self.e[i] + n)

    def start_round(self):
        """Apply chaos and companion cards, then initialize the action budget."""
        c, q = (self.cs[self.r], self.ps[self.r])
        self.c = c
        self.q = q
        self.seenc.add(c)
        self.seenp.add(q)
        for t in self.deck[c]:
            self.v[t] += 1
        if c in (6, 7, 14):
            self.e = [max(0, e - 1) for e in self.e]
        self.speed = 1 if c in (10, 11) else 2
        self.tax = int(c in (8, 9))
        self.bonus = int(q == 9)
        self.a = [3, 3]
        self.f = True
        self.val = True
        self.talked = False
        self.phase = 'actions'
        self.rem = 0
        if q in (0, 2, 8):
            self.phase = 'remove'
            self.rem = min(2 if q == 2 else 1, sum(self.v))
        if self.rem == 0 and self.phase == 'remove':
            self.phase = 'actions'
        if q in (1, 4, 5, 10, 15):
            for i in range(2):
                self.gain(i, {1: 2, 5: 3}.get(q, 1))
        if q in (3, 13):
            self.phase = 'energy'
        if q in (6, 14):
            self.phase = 'extra'
        if q == 7:
            self.phase = 'teleport'
        if q == 12:
            self.phase = 'free0'

    def cost(self, discount=False):
        return max(0, 1 + self.tax - self.bonus - int(discount))

    def legal(self):
        """Return actions permitted in the current card-resolution or play phase."""
        if self.phase == 'remove':
            return [('remove', 0, t) for t in range(1, 12) if self.v[t]]
        if self.phase in ('energy', 'extra'):
            return [('choose', i, 0) for i in range(2)]
        if self.phase == 'teleport':
            return [('teleport', i, 0) for i in range(2)]
        if self.phase in ('free0', 'free1'):
            i = int(self.phase[-1])
            return [('free_move', i, t) for t in range(1, 13) if D[self.p[i], t] <= self.speed]
        out = [('end', 0, 0)]
        if self.val and self.v[self.p[1]]:
            out.append(('free_queue', 1, 0))
        for i in range(2):
            if not self.a[i]:
                continue
            p = self.p[i]
            out += [('move', i, t) for t in range(1, 13) if 0 < D[p, t] <= self.speed]
            if self.v[p]:
                out.append(('queue', i, 0))
                if self.e[i] >= self.cost():
                    out.append(('demo', i, 0))
                if i == 0 and self.f and (self.e[i] >= self.cost(True)):
                    out.append(('discount_demo', i, 0))
            if p == 12 and self.e[i] < 6:
                out.append(('rest', i, 0))
            if self.p[0] == self.p[1] and (not self.talked) and (min(self.e) < 6):
                out.append(('talk', i, 0))
            out.append(('pass', i, 0))
        return out

    def mask(self):
        m = np.zeros(len(A), dtype=bool)
        for a in self.legal():
            m[IDX[a]] = True
        return m

    def obs(self):
        """Encode the state in the original checkpoint-compatible feature order."""
        one = lambda x, n: [float(j == x) for j in range(n)]
        return np.array(one(self.p[0] - 1, 12) + one(self.p[1] - 1, 12) + [x / 4 for x in self.v[1:12]] + [x / 6 for x in self.e] + [x / 4 for x in self.a] + [self.r / 7, min(self.demo, 18) / 18, self.speed / 2, self.tax, self.bonus, self.f, self.val, self.talked, self.rem / 2, self.target / 18, self.limit / 9] + one(PHASES.index(self.phase), len(PHASES)) + one(self.c, 16) + one(self.q, 16) + [int(j in self.seenc) for j in range(16)] + [int(j in self.seenp) for j in range(16)], dtype=np.float32)

    def finish(self):
        """Apply end-of-round effects and check loss/win conditions."""
        if self.q == 11 and self.p[0] == self.p[1]:
            self.gain(0, 2)
            self.gain(1, 2)
        if sum(self.v) >= self.limit:
            self.done = True
            self.reason = 'crowd'
        elif self.r == 7:
            self.done = True
            self.reason = 'win' if self.demo >= self.target and min(self.e) > 0 else 'energy' if min(self.e) == 0 else 'demo'
        else:
            self.r += 1
            self.start_round()

    def step(self, action):
        """Execute a legal action index and return observation, reward and terminal flag."""
        op, i, t = A[int(action)]
        assert (op, i, t) in self.legal()
        before = self.demo
        if self.phase == 'remove':
            self.v[t] -= 1
            self.rem -= 1
            if self.q == 0:
                self.demo += 1
            if self.rem == 0:
                self.phase = 'actions'
        elif self.phase == 'energy':
            self.gain(i, 2)
            self.phase = 'actions'
        elif self.phase == 'extra':
            self.a[i] += 1
            self.phase = 'actions'
        elif self.phase == 'teleport':
            self.p[i] = self.p[1 - i]
            self.phase = 'actions'
        elif self.phase in ('free0', 'free1'):
            self.p[i] = t
            self.phase = 'free1' if i == 0 else 'actions'
        elif op == 'end':
            self.finish()
        elif op == 'free_queue':
            self.v[self.p[1]] -= 1
            self.val = False
            self.stats['valeria'] += 1
        else:
            self.a[i] -= 1
            if op == 'move':
                self.p[i] = t
                self.stats['move'] += 1
            if op in ('demo', 'discount_demo'):
                self.e[i] -= self.cost(op == 'discount_demo')
                self.tax = self.bonus = 0
                self.v[self.p[i]] -= 1
                self.demo += 1
                if op == 'discount_demo':
                    self.f = False
                    self.stats['francesco'] += 1
            if op == 'queue':
                self.v[self.p[i]] -= 1
            if op == 'rest':
                self.gain(i, 2)
                self.stats['rest'] += 1
            if op == 'talk':
                self.gain(0, 1)
                self.gain(1, 1)
                self.talked = True
                self.stats['talk'] += 1
        self.stats['shared_steps'] += int(self.p[0] == self.p[1])
        reward = (1.0 if self.reason == 'win' else -1.0) if self.done else 0.0
        reward += self.shaping * (min(self.demo, self.target) - min(before, self.target))
        return (self.obs(), reward, self.done)
