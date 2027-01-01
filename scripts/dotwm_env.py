"""CausalGrid-2D (docs/DOT_OPERATOR_WORLD_MODEL_20270101.md section 4.1): a ground-truth simulator with non-commuting
mechanisms on an 8 x 8 board, for the DOT-WM pilot. Pure numpy, seeded, generated on the fly.

Static layer (per episode, never changes): floor / wall / door (colour 0 or 1) / portal A / portal B, plus a 3 x 3 zone.
Dynamic layer per cell: object type (0 empty, 1 block, 2 magnet +, 3 magnet -), value 0..7, lock 0/1; and the open flag
of the two door colours. Dynamic cell class = ((type * 8 + value) * 2 + lock) * 2 + door_open_here (128 classes;
door_open_here is 0 on non-door cells). Static cell class = kind (0..5) * 2 + zone (12 classes).

Mechanisms k (parameter u):
  0 GravitySlide(dir 0..3 = N, S, E, W)   unlocked objects slide until a wall, closed door, edge or object
  1 RotateRegion(quadrant 0..3)           objects in the 4 x 4 quadrant rotate 90 degrees clockwise (blocked ones stay)
  2 ToggleDoor(colour 0..1)               flip that colour's doors (a door with an object on it stays open)
  3 ZoneAdd(delta 0..1 -> +1 / +2)        unlocked objects in the zone: value = (value + delta) mod 8
  4 MagnetPulse                           each magnet steps once toward the nearest opposite magnet in its row / column
                                          with a clear line between them (heavy, relational)
  5 PortalSwap                            swap the dynamic contents of portal A and portal B (heavy, long range)
  continual (not in pretraining): 6 MergeEqual(axis 0..1) adjacent equal-value unlocked blocks merge into the first
                                  (value + 1 mod 8), 7 FreezeZone (lock every object in the zone)
Each mechanism has 4 parameter slots (unused slots map to parameter 0). Held-out ordered pairs in pretraining:
(5 -> 0), (2 -> 4), (1 -> 3) are never adjacent in training sequences.
"""
import numpy as np

H = W = 8
N = H * W
N_DYN, N_STAT, N_MECH, N_PARAM = 128, 12, 8, 4
NPARAM = (4, 4, 2, 2, 1, 1, 2, 1)  # number of valid parameter values per mechanism
HELD_OUT_PAIRS = ((5, 0), (2, 4), (1, 3))
FLOOR, WALL, DOOR0, DOOR1, PORTA, PORTB = range(6)


class Board:
    """One episode: static kind (H, W), zone (H, W) bool; dynamic typ / val / lock (H, W) int, door_open (2,) bool."""

    def __init__(self, rng, n_obj=(8, 14), n_wall=(3, 6)):
        kind = np.zeros((H, W), np.int64)
        free = [(r, c) for r in range(H) for c in range(W)]
        rng.shuffle(free)
        it = iter(free)
        for _ in range(rng.integers(*n_wall)):
            kind[next(it)] = WALL
        for k in (DOOR0, DOOR1, PORTA, PORTB):
            kind[next(it)] = k
        self.kind = kind
        r0, c0 = rng.integers(0, H - 2), rng.integers(0, W - 2)
        self.zone = np.zeros((H, W), bool)
        self.zone[r0:r0 + 3, c0:c0 + 3] = True
        self.door_open = rng.integers(0, 2, 2).astype(bool)
        self.typ = np.zeros((H, W), np.int64)
        self.val = np.zeros((H, W), np.int64)
        self.lock = np.zeros((H, W), np.int64)
        cells = [(r, c) for r in range(H) for c in range(W) if kind[r, c] == FLOOR]
        rng.shuffle(cells)
        for r, c in cells[:rng.integers(*n_obj)]:
            self.typ[r, c] = rng.choice([1, 1, 2, 3])
            self.val[r, c] = rng.integers(0, 8)
        # council R53 (Codex / agy): some objects start locked, so the base blocks learn to handle locks (G3 later)
        m = (self.typ > 0) & (rng.random((H, W)) < .1)
        self.lock[m] = 1
        # make the relational / long-range mechanisms act often (they were no-ops 60-95% of the time):
        for k, p in ((PORTA, .8), (PORTB, .5)):  # objects on the portals
            if rng.random() < p:
                r, c = np.argwhere(kind == k)[0]
                self.typ[r, c], self.val[r, c] = rng.choice([1, 2, 3]), rng.integers(0, 8)
        for _ in range(2):  # an opposite magnet pair on one row or column with a clear gap of 1-3 cells
            for _try in range(20):
                horiz = rng.random() < .5
                r, c, gap = int(rng.integers(0, H)), int(rng.integers(0, W)), int(rng.integers(2, 5))
                r2, c2 = (r, c + gap) if horiz else (r + gap, c)
                if r2 >= H or c2 >= W:
                    continue
                line = [(r, c + i) for i in range(gap + 1)] if horiz else [(r + i, c) for i in range(gap + 1)]
                if all(kind[x] == FLOOR for x in line) and all(self.typ[x] == 0 for x in line):
                    self.typ[r, c], self.typ[r2, c2] = 2, 3
                    self.val[r, c], self.val[r2, c2] = rng.integers(0, 8), rng.integers(0, 8)
                    break
        for _try in range(20):  # an adjacent equal-value block pair (for the continual MergeEqual)
            r, c = int(rng.integers(0, H)), int(rng.integers(0, W - 1))
            dr, dc = (0, 1) if rng.random() < .5 else (1, 0)
            r2, c2 = r + dr, c + dc
            if r2 < H and c2 < W and kind[r, c] == FLOOR and kind[r2, c2] == FLOOR and not self.typ[r, c] and not self.typ[r2, c2]:
                v = rng.integers(0, 8)
                self.typ[r, c] = self.typ[r2, c2] = 1
                self.val[r, c] = self.val[r2, c2] = v
                break

    def copy(self):
        b = Board.__new__(Board)
        b.kind, b.zone = self.kind, self.zone
        b.door_open = self.door_open.copy()
        b.typ, b.val, b.lock = self.typ.copy(), self.val.copy(), self.lock.copy()
        return b

    def blocked(self, r, c):
        """Cell cannot receive an object: off board, wall, or closed door."""
        if not (0 <= r < H and 0 <= c < W):
            return True
        k = self.kind[r, c]
        return k == WALL or (k == DOOR0 and not self.door_open[0]) or (k == DOOR1 and not self.door_open[1])

    def move(self, a, b):
        (r, c), (r2, c2) = a, b
        self.typ[r2, c2], self.val[r2, c2], self.lock[r2, c2] = self.typ[r, c], self.val[r, c], self.lock[r, c]
        self.typ[r, c] = self.val[r, c] = self.lock[r, c] = 0

    def dyn(self):
        door_here = np.zeros((H, W), np.int64)
        door_here[self.kind == DOOR0] = int(self.door_open[0])
        door_here[self.kind == DOOR1] = int(self.door_open[1])
        return (((self.typ * 8 + self.val) * 2 + self.lock) * 2 + door_here).reshape(-1)

    def stat(self):
        return (self.kind * 2 + self.zone.astype(np.int64)).reshape(-1)


DIRS = ((-1, 0), (1, 0), (0, 1), (0, -1))  # N, S, E, W


def gravity(b, d):
    dr, dc = DIRS[d]
    rows = range(H) if dr <= 0 else range(H - 1, -1, -1)
    cols = range(W) if dc <= 0 else range(W - 1, -1, -1)
    order = [(r, c) for r in rows for c in cols]  # leading edge first
    for r, c in order:
        if b.typ[r, c] == 0 or b.lock[r, c]:
            continue
        rr, cc = r, c
        while not b.blocked(rr + dr, cc + dc) and b.typ[rr + dr, cc + dc] == 0:
            rr, cc = rr + dr, cc + dc
        if (rr, cc) != (r, c):
            b.move((r, c), (rr, cc))


def rotate(b, q):
    r0, c0 = (q // 2) * 4, (q % 2) * 4
    objs = [(r, c) for r in range(r0, r0 + 4) for c in range(c0, c0 + 4) if b.typ[r, c]]
    snap = {(r, c): (b.typ[r, c], b.val[r, c], b.lock[r, c]) for r, c in objs}
    for r, c in objs:
        b.typ[r, c] = b.val[r, c] = b.lock[r, c] = 0
    taken = set()
    plan = {}
    for r, c in objs:  # clockwise: (i, j) -> (j, 3 - i) inside the quadrant
        i, j = r - r0, c - c0
        t = (r0 + j, c0 + 3 - i)
        plan[(r, c)] = t
    for r, c in objs:  # blocked destinations keep the object in place
        t = plan[(r, c)]
        if b.blocked(*t):
            plan[(r, c)] = (r, c)
    for r, c in objs:
        t = plan[(r, c)]
        if t in taken:
            t = (r, c)
        if t in taken:  # its own cell was taken by a mover: find any free cell of the quadrant deterministically
            t = next(x for x in ((rr, cc) for rr in range(r0, r0 + 4) for cc in range(c0, c0 + 4))
                     if x not in taken and not b.blocked(*x))
        taken.add(t)
        b.typ[t], b.val[t], b.lock[t] = snap[(r, c)]


def toggle(b, color):
    door = DOOR0 if color == 0 else DOOR1
    occupied = any(b.typ[r, c] for r, c in zip(*np.nonzero(b.kind == door)))
    if b.door_open[color] and occupied:
        return
    b.door_open[color] = not b.door_open[color]


def zone_add(b, delta):
    m = b.zone & (b.typ > 0) & (b.lock == 0)
    b.val[m] = (b.val[m] + delta + 1) % 8


def magnets(b):
    mags = [(r, c) for r in range(H) for c in range(W) if b.typ[r, c] in (2, 3)]
    moves = {}
    for r, c in mags:
        if b.lock[r, c]:
            continue
        opp = 5 - b.typ[r, c]
        best = None
        for dr, dc in DIRS:
            rr, cc, dist = r + dr, c + dc, 1
            while 0 <= rr < H and 0 <= cc < W and not b.blocked(rr, cc):
                if b.typ[rr, cc]:
                    if b.typ[rr, cc] == opp and dist >= 2 and (best is None or dist < best[0]):
                        best = (dist, dr, dc)
                    break
                rr, cc, dist = rr + dr, cc + dc, dist + 1
        if best is not None:
            moves[(r, c)] = (r + best[1], c + best[2])
    targets = {}
    for s, t in sorted(moves.items()):
        targets.setdefault(t, []).append(s)
    for t, srcs in sorted(targets.items()):
        if len(srcs) == 1 and b.typ[t] == 0:
            b.move(srcs[0], t)


def portal(b):
    a = tuple(np.argwhere(b.kind == PORTA)[0])
    c = tuple(np.argwhere(b.kind == PORTB)[0])
    for arr in (b.typ, b.val, b.lock):
        arr[a], arr[c] = arr[c], arr[a]


def merge(b, axis):
    dr, dc = (0, 1) if axis == 0 else (1, 0)
    for r in range(H):
        for c in range(W):
            r2, c2 = r + dr, c + dc
            if r2 >= H or c2 >= W:
                continue
            if (b.typ[r, c] == 1 and b.typ[r2, c2] == 1 and not b.lock[r, c] and not b.lock[r2, c2]
                    and b.val[r, c] == b.val[r2, c2]):
                b.val[r, c] = (b.val[r, c] + 1) % 8
                b.typ[r2, c2] = b.val[r2, c2] = b.lock[r2, c2] = 0


def freeze(b):
    b.lock[b.zone & (b.typ > 0)] = 1


MECH = (lambda b, u: gravity(b, u), lambda b, u: rotate(b, u), lambda b, u: toggle(b, u), lambda b, u: zone_add(b, u),
        lambda b, u: magnets(b), lambda b, u: portal(b), lambda b, u: merge(b, u), lambda b, u: freeze(b))


def step(b, k, u):
    b = b.copy()
    MECH[k](b, int(u))
    return b


def markov_seq(rng, L):
    """Council R53 (Codex): k_1 uniform, transitions uniform 1/6 except inside the 3 x 3 block rows {5, 2, 1} x
    cols {0, 4, 3}: the held-out edges get 0 and the other six 1/4, so every k keeps a uniform marginal."""
    P = np.full((6, 6), 1 / 6)
    rows, cols = (5, 2, 1), (0, 4, 3)
    for i in rows:
        for j in cols:
            P[i, j] = 0. if (i, j) in HELD_OUT_PAIRS else .25
    ks = [int(rng.integers(0, 6))]
    for _ in range(L - 1):
        ks.append(int(rng.choice(6, p=P[ks[-1]])))
    return ks


def sample_seq(rng, L, mechs=range(6), forbid=HELD_OUT_PAIRS, require=None):
    """Mechanism / parameter sequence of length L; forbidden adjacent pairs excluded; with require=(a, b) the pair is
    placed at a random position (OOD-pair evaluation)."""
    mechs = list(mechs)
    for _ in range(1000):
        ks = [int(rng.choice(mechs)) for _ in range(L)]
        if require is not None:
            i = int(rng.integers(0, L - 1))
            ks[i], ks[i + 1] = require
        pairs = set(zip(ks, ks[1:]))
        bad = set(forbid or ()) - ({tuple(require)} if require is not None else set())
        if not pairs & bad:
            us = [int(rng.integers(0, NPARAM[k])) for k in ks]
            return ks, us
    raise RuntimeError('could not sample a sequence')


def episode(rng, L, **kw):
    """(static (N,), dyn states (L + 1, N), mechanisms (L,), params (L,)); boards with no effect are not filtered."""
    b = Board(rng)
    ks, us = sample_seq(rng, L, **kw)
    states = [b.dyn()]
    for k, u in zip(ks, us):
        b = step(b, k, u)
        states.append(b.dyn())
    return b.stat(), np.stack(states), np.array(ks), np.array(us)


def batch(rng, B, L, **kw):
    eps = [episode(rng, L, **kw) for _ in range(B)]
    return tuple(np.stack(x) for x in zip(*eps))


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    s, x, k, u = batch(rng, 4, 4)
    print(s.shape, x.shape, k.shape, u.shape, 'changed cells per step', (x[:, 1:] != x[:, :-1]).sum(-1).mean(0))
    # non-commutativity check: slide N then E vs E then N
    b = Board(np.random.default_rng(1))
    d1 = step(step(b, 0, 0), 0, 2).dyn()
    d2 = step(step(b, 0, 2), 0, 0).dyn()
    print('slide N->E vs E->N differ in', int((d1 != d2).sum()), 'cells')
    for kk in range(8):
        diffs = []
        r2 = np.random.default_rng(5)
        for _ in range(200):
            bb = Board(r2)
            diffs.append(int((step(bb, kk, int(r2.integers(0, NPARAM[kk]))).dyn() != bb.dyn()).sum()))
        print('mechanism', kk, 'mean cells changed', round(float(np.mean(diffs)), 2), 'no-op rate', round(float(np.mean(np.array(diffs) == 0)), 2))


def train_batch(rng, B, L):
    """Pretraining batch: Markov sequences without held-out edges (council R53)."""
    eps = []
    for _ in range(B):
        b = Board(rng)
        ks = markov_seq(rng, L)
        us = [int(rng.integers(0, NPARAM[k])) for k in ks]
        states = [b.dyn()]
        for k, u in zip(ks, us):
            b = step(b, k, u)
            states.append(b.dyn())
        eps.append((b.stat(), np.stack(states), np.array(ks), np.array(us)))
    return tuple(np.stack(x) for x in zip(*eps))


def run(b, ks, us):
    states = [b.dyn()]
    for k, u in zip(ks, us):
        b = step(b, k, u)
        states.append(b.dyn())
    return np.stack(states)


def swap_pairs(rng, n, L=4):
    """Main test (council R53): the same board and arguments, P, A, B, S (A -> B held out, the only held-out edge) and
    P, B, A, S (all edges seen); kept only when the two final boards differ. n pairs split evenly over the three pairs.
    Returns dict type -> (static, states_fwd, ks_fwd, us_fwd, states_rev, ks_rev, us_rev)."""
    out = {}
    for (A, Bm) in HELD_OUT_PAIRS:
        rows = []
        while len(rows) < n // 3:
            b = Board(rng)
            if L == 2:
                P = S = None
                kf, kr = [A, Bm], [Bm, A]
            else:
                P, S = int(rng.integers(0, 6)), int(rng.integers(0, 6))
                kf, kr = [P, A, Bm, S], [P, Bm, A, S]
                edges_f, edges_r = set(zip(kf, kf[1:])), set(zip(kr, kr[1:]))
                if (edges_f - {(A, Bm)}) & set(HELD_OUT_PAIRS) or edges_r & set(HELD_OUT_PAIRS):
                    continue
            ua, ub = int(rng.integers(0, NPARAM[A])), int(rng.integers(0, NPARAM[Bm]))
            upre = [] if L == 2 else [int(rng.integers(0, NPARAM[P]))]
            upost = [] if L == 2 else [int(rng.integers(0, NPARAM[S]))]
            uf, ur = upre + [ua, ub] + upost, upre + [ub, ua] + upost
            xf, xr = run(b, kf, uf), run(b, kr, ur)
            if (xf[-1] != xr[-1]).any():
                rows.append((b.stat(), xf, np.array(kf), np.array(uf), xr, np.array(kr), np.array(ur)))
        out[f'{A}{Bm}'] = tuple(np.stack(z) for z in zip(*rows))
    return out


def one_step_changed(rng, n, k):
    """n one-step examples of mechanism k that change the board (G0 per-rule check)."""
    rows = []
    while len(rows) < n:
        b = Board(rng)
        u = int(rng.integers(0, NPARAM[k]))
        x = run(b, [k], [u])
        if (x[0] != x[1]).any():
            rows.append((b.stat(), x, np.array([k]), np.array([u])))
    return tuple(np.stack(z) for z in zip(*rows))
