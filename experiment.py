"""Reproduce the numerical examples in Magic.pdf with Python's standard library.

Use Python 3.12. No Clifford phases are sampled. Signs do not affect these
extraction tests, and known signs can be absorbed into Pauli representatives.
Each job has its own deterministic seed. Children only return counts.
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 731921
TIMES = (0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 112, 128,
         144, 160, 176, 192, 224, 256, 288, 320, 384)


def eliminate_aux(rows, k):
    """After binary row elimination, keep constraints on the 2k logical axes.

    Bits 2i,2i+1 are X_i,Y_i. Higher columns are ancilla Z dressings.
    Rows are linear constraints imposed by the erased Pauli algebra.
    """
    pivots = {}
    residual = []
    for r in rows:
        while r.bit_length() > 2*k:
            b = r.bit_length()
            if b not in pivots:
                pivots[b] = r
                break
            r ^= pivots[b]
        else:
            if r:
                residual.append(r)
    return residual


def columns(rows, k):
    """Transpose residual checks into the syndromes of X_i and Y_i."""
    out = [0]*(2*k)
    for j, row in enumerate(rows):
        b = 1 << j
        while row:
            x = row & -row
            out[x.bit_length()-1] |= b
            row ^= x
    return out


def zero_tests(c):
    """Exact tests for a pure T and for any outside-octahedron output.

    The latter needs one weight-one label and its opposite axis dressed by
    at most two other X or Y factors, on mutually distinct sites.
    """
    zeros = [i for i, x in enumerate(c) if x == 0]
    if not zeros:
        return False, False
    if any(c[i ^ 1] == 0 for i in zeros):
        return True, True
    freq = Counter(c)
    for i in zeros:
        target = c[i ^ 1]
        if freq[target] > 1:  # another site supplies the required syndrome
            return False, True
        for j, x in enumerate(c):
            if (i >> 1) == (j >> 1):
                continue
            y = target ^ x
            excluded = int(y == 0) + int(y == target) + int(c[j ^ 1] == y)
            # y cannot equal x since target != 0.
            if freq[y] > excluded:
                return False, True
    return False, False


def triangle(c):
    """Sufficient one-measurement witness, NOT an exhaustive protocol search.

    Find three weight-3 logical strings. Each pair must share one site on
    opposite axes, and all three contact sites must be distinct.
    Build edges incrementally and stop at the first six-site triangle.
    """
    where = defaultdict(list)
    for i, x in enumerate(c):
        where[x].append(i)
    incident = defaultdict(list)
    edges = []
    adj = []
    for i, x in enumerate(c):
        for j in range((i | 1)+1, len(c)):
            for h in where.get(x ^ c[j], ()):
                if h <= (j | 1):
                    continue
                u = (i, j, h)
                mask = sum(1 << (a//2) for a in u)
                neighbors = set()
                for a in u:
                    for b in incident[a ^ 1]:
                        if (mask & edges[b]).bit_count() != 1:
                            continue
                        for g in adj[b] & neighbors:
                            if (mask | edges[g] | edges[b]).bit_count() == 6:
                                return True
                        neighbors.add(b)
                m = len(edges)
                for b in neighbors:
                    adj[b].add(m)
                adj.append(neighbors)
                edges.append(mask)
                for a in u:
                    incident[a].append(m)
    return False


def gram_rank(rows):
    """Rank of the alternating Gram matrix; rows are integer (x,z) pairs."""
    g = [0]*len(rows)
    for i, (x, z) in enumerate(rows):
        for j in range(i):
            y, w = rows[j]
            if ((x & w) ^ (z & y)).bit_count() & 1:
                g[i] |= 1 << j
                g[j] |= 1 << i
    pivots = {}
    for r in g:
        while r:
            j = r.bit_length()
            if j not in pivots:
                pivots[j] = r
                break
            r ^= pivots[j]
    return len(pivots)


def sample_checks(k, s, e, rng):
    """Exact uniform Clifford marginal via a projected random symplectic plane.

    A full implementation would sample 2e iid binary Pauli rows on n=k+s
    sites and condition their symplectic Gram matrix on being invertible.
    All nondegenerate 2e-planes have equally many ordered bases.

    Here we integrate out discarded rows. Let l be the rank of the s ancilla
    X columns, sampled by adding iid columns of length 2e. Change row basis
    to put their nonzero pivots at the top. The d=2e-l rows below them
    are exactly the residual logical constraints. Their logical parts are
    still iid uniform, including any zeros before conditioning. In the Gram
    matrix the top l by l block is uniform alternating and the l by d cross
    block is uniform independent, from the free ancilla Z columns. Remove
    the nondegenerate part of the bottom block by a Schur complement. If
    its nullity is u, acceptance requires a full-column-rank l by u binary
    cross block, then an invertible alternating block of size l-u.
    The two loops below implement these exact probabilities with fair bits.
    No iid approximation of syndrome columns is used.
    """
    D = 2*e
    while True:
        l = 0
        for _ in range(s):
            if l == D:
                break
            if rng.getrandbits(D-l):
                l += 1
        d = D-l
        pairs = [(rng.getrandbits(k), rng.getrandbits(k)) for _ in range(d)]
        u = d - gram_rank(pairs)
        if u > l or any(not rng.getrandbits(l-j) for j in range(u)):
            continue
        if any(not rng.getrandbits(j) for j in range(1, l-u, 2)):
            continue
        return pairs


def axis_checks(pairs, k):
    # X_i anticommutes with an erased row if its z_i=1, Y_i if x_i+z_i=1.
    c = [0]*(2*k)
    for j, (x, z) in enumerate(pairs):
        b = 1 << j
        for off, y in enumerate((z, x ^ z)):
            while y:
                bit = y & -y
                c[2*(bit.bit_length()-1)+off] |= b
                y ^= bit
    return c


def global_job(job):
    k, s, e, count, check_triangle, seed = job
    rng = random.Random(seed)
    exact = mixed = reached = 0
    for _ in range(count):
        c = axis_checks(sample_checks(k, s, e, rng), k)
        f, g = zero_tests(c)
        exact += f
        mixed += g
        if check_triangle:
            reached += (g or triangle(c))
    r = 2*e-s
    return (k, s, e, r, count, exact, mixed, reached if check_triangle else "",
            f"{1-math.exp(-k*2.0**(-2*r)):.9f}",
            f"{1-math.exp(-2*k*2.0**(-r)):.9f}", seed)


def symp4(x, y):
    return (((x & 5) << 1 | (x & 10) >> 1) & y).bit_count() & 1


def gates():
    """All 720 binary two-qubit Clifford transformations on (x1,z1,x2,z2)."""
    result = []
    for a in range(1, 16):
        for b in range(1, 16):
            if symp4(a, b):
                others = [c for c in range(1, 16)
                          if not symp4(a, c) and not symp4(b, c)]
                result.extend((a, b, c, d) for c in others for d in others
                              if symp4(c, d))
    assert len(result) == len(set(result)) == 720
    return tuple(result)


def local_job(job):
    """Double join of three equal blocks. All site labels here are zero based."""
    n, e, steps, count, seed = job
    k, block = n//2, n//3
    assert n % 6 == 0 and 0 <= e <= n
    cut = {(block-1)*2, (2*block-1)*2}
    start = (n-e)//2
    rng = random.Random(seed)
    choose = rng.choice
    gate_set = gates()
    stats = {t: Counter() for t in steps}
    for _ in range(count):
        # Each site is an x,z pair of packed responses to all initial axes.
        v = []
        for i in range(k):
            v.extend((3 << (2*i), 2 << (2*i), 0, 1 << (2*k+i)))
        for t in range(-4*block, max(steps)+1):
            if t in steps:
                # To test each side alone, erase everything outside that side.
                def access(erased):
                    return zero_tests(columns(eliminate_aux(erased, k), k))
                f, g = access(v[2*start:2*(start+e)])
                lf, lg = access(v[2*start:])
                rf, rg = access(v[:2*(start+e)])
                # Same number of accessible sites, in one centered interval.
                center = e//2
                cf, cg = access(v[:2*center]+v[2*(center+n-e):])
                # A single interval adjacent to the left end is a second control.
                ef, eg = access(v[2*(n-e):])
                assert (lf or rf) <= f <= g and (lg or rg) <= g
                stats[t].update(exact=f, mixed=g, left=lg, right=rg,
                                either=lg or rg, either_exact=lf or rf,
                                joint_only=g and not (lg or rg),
                                joint_without_exact=g and not (lg or rg or f),
                                center_exact=cf, center=cg, edge_exact=ef, edge=eg,
                                split_over_center=g and not cg,
                                center_over_split=cg and not g,
                                split_over_edge=g and not eg,
                                edge_over_split=eg and not g)
            if t == max(steps):
                break
            for p in range(2*(t % 2), 2*n-2, 4):
                if t < 0 and p in cut:
                    continue
                a, b, c, d = v[p:p+4]
                ab, cd = a ^ b, c ^ d
                vals = (0, a, b, ab, c, a ^ c, b ^ c, ab ^ c,
                        d, a ^ d, b ^ d, ab ^ d, cd, a ^ cd, b ^ cd, ab ^ cd)
                i, j, l, h = choose(gate_set)
                v[p:p+4] = vals[i], vals[j], vals[l], vals[h]
    return [stats[t] for t in steps]


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--chains", type=int, default=2048, help="must be a multiple of 16")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--which", choices=("all", "global", "local"), default="all")
    parser.add_argument("--output", type=Path, default=HERE / "data")
    a = parser.parse_args()
    assert a.samples > 0 and a.chains > 0 and a.chains % 16 == 0
    a.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        if a.which in ("all", "global"):
            jobs = []
            for k in (16, 64, 256, 1024):
                for r in range(0, 19 if k == 64 else 15, 2):
                    jobs.append((k, k, (k+r)//2, a.samples, k == 64, SEED+100*k+r))
            jobs.append((48, 48, 27, a.samples, False, SEED+4806))
            records = list(pool.map(global_job, jobs))
            write_csv(a.output / "global.csv",
                      "k s e r samples exact mixed constructive_one poisson_exact poisson_mixed seed",
                      records)
            print("global", len(records), "settings,", len(records)*a.samples, "draws")
        if a.which in ("all", "local"):
            batches = [(96, 27, TIMES, a.chains//16, SEED+1000000+i) for i in range(16)]
            runs = list(pool.map(local_job, batches))
            fields = ("exact mixed left right either either_exact joint_only joint_without_exact "
                      "center_exact center edge_exact edge split_over_center center_over_split "
                      "split_over_edge edge_over_split")
            totals = [(96, 48, 27, t, a.chains,
                       *(sum(b[i][field] for b in runs) for field in fields.split()))
                      for i, t in enumerate(TIMES)]
            write_csv(a.output / "joining.csv", "n k e t samples "+fields, totals)
            print("local", len(TIMES), "times along", a.chains, "trajectories")


if __name__ == "__main__":
    main()

