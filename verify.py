"""Independent small-system and sampling checks. Requires NumPy.

Run 'python verify.py'. No downloaded data or internet connection is needed.
"""
import csv
import itertools as it
import math
from pathlib import Path
import random
import numpy as np

import experiment as ex
import window

HERE = Path(__file__).resolve().parent
eye, X, Y, Z = (np.eye(2), np.array([[0, 1], [1, 0]]),
                np.array([[0, -1j], [1j, 0]]), np.diag([1., -1.]))
pauli = dict(zip("IXYZ", (eye, X, Y, Z)))
ket = np.array([1, (1+1j)/math.sqrt(2)])/math.sqrt(2)


def tensor(xs):
    out = np.array([1.])
    for x in xs:
        out = np.kron(out, x)
    return out


def mat(word):
    return tensor(pauli[t] for t in word)


def mean(rho, op):
    val = np.trace(rho @ op)
    assert abs(val.imag) < 2e-12
    return val.real


def triangle_matrix():
    psi = tensor([ket]*6)
    P, Q, R = (mat(w) for w in ("XXIXII", "YIXIXI", "IYYIIX"))
    for left, right in it.combinations([P, Q, R], 2):
        assert np.allclose(left@right, -right@left)
    L = -1j*P@Q
    M = L@R
    assert np.allclose(M, M.conj().T) and np.allclose(M@M, np.eye(64))
    # The flag is copied to an auxiliary |0> and its copy is traced out.
    # This kills both off-diagonal flag blocks. Compute the other 8 moments.
    rho = np.zeros((4, 4), complex)
    for large, small in zip([np.eye(64), P, Q, L], [eye, X, Y, Z]):
        for flag, output in zip([np.eye(64), M], [eye, Z]):
            rho += np.vdot(psi, large @ flag @ psi)*np.kron(small, output)/4
    t = 2**-1.5
    target = (np.eye(4)+t*(mat("XI")+mat("YI")+mat("ZZ")))/4
    assert np.max(abs(rho-target)) < 1e-12
    assert min(np.linalg.eigvalsh(rho)) > 0
    # All anticommuting ordered pairs of two-qubit Paulis.
    ops = [mat(a+b) for a, b in it.product("IXYZ", repeat=2)]
    scores = [sum(abs(mean(rho, C)) for C in (A, B, -1j*A@B))
              for A, B in it.product(ops, repeat=2) if np.allclose(A@B, -B@A)]
    assert len(scores) == 120 and abs(max(scores)-2*t) < 1e-12
    for flag in (0, 1):
        block = rho[flag::2, flag::2]
        assert abs(np.trace(block)-.5) < 1e-12
        b = [mean(2*block, C) for C in (X, Y, Z)]
        assert np.allclose(b, [t, t, t*(-1)**flag])
        assert sum(abs(x) for x in b) > 1
    print("6 -> 2 matrix: 120 pairs, zero best %.9f, either flag %.9f"
          % (max(scores), 3*t))


def brute(c):
    """All I/X/Y words and all anticommuting pairs, without the weight cutoff."""
    k = len(c)//2
    words = []
    for choices in it.product((0, 1, 2), repeat=k):
        syn = 0
        for j, b in enumerate(choices):
            if b:
                syn ^= c[2*j+b-1]
        if syn == 0:
            words.append((choices, k-choices.count(0)))
    best = 0.
    adj = [[] for _ in words]
    trip = False
    for i, (u, w) in enumerate(words):
        for j in range(i):
            v, h = words[j]
            overlap = [x for x in range(k) if u[x] and v[x]]
            if sum(u[x] != v[x] for x in overlap) % 2:
                best = max(best, 2**(-w/2)+2**(-h/2))
                if w == h == 3 and len(overlap) == 1:
                    adj[i].append(j)
                    adj[j].append(i)
    for i, ns in enumerate(adj):
        for j, l in it.combinations(ns, 2):
            if l in adj[j]:
                union = sum(any(words[p][0][a] for p in (i, j, l)) for a in range(k))
                if union == 6:
                    trip = True
                    break
        if trip:
            break
    return (best > math.sqrt(2)-1e-10, best > 1+1e-10), trip


def test_search():
    rng = random.Random(5463942)
    n = 0
    for k in range(2, 8):
        for _ in range(150):
            d = rng.randint(max(1, k-3), k+4)
            c = [rng.getrandbits(d) for _ in range(2*k)]
            zero, tri = brute(c)
            assert zero == ex.zero_tests(c)
            assert tri == ex.triangle(c)
            n += 1
    print("Full-word enumeration: %d checks PASS" % n)


def direct(k, s, e, rng):
    """Sample the full 2e-by-2n random rows with no analytic marginalization."""
    n = k+s
    while True:
        pairs = [(rng.getrandbits(n), rng.getrandbits(n)) for _ in range(2*e)]
        # Independently check nondegeneracy by removing hyperbolic pairs.
        work = pairs[:]
        while work:
            u = work.pop()
            def prod(v, w):
                return ((v[0] & w[1]).bit_count()+(v[1] & w[0]).bit_count()) % 2
            j = next((i for i, v in enumerate(work) if prod(u, v)), None)
            if j is None:
                break
            v = work.pop(j)
            work = [(w[0] ^ (u[0]*prod(v,w)) ^ (v[0]*prod(u,w)),
                     w[1] ^ (u[1]*prod(v,w)) ^ (v[1]*prod(u,w))) for w in work]
        else:
            # Compute the quotient by the auxiliary dressing columns.
            def col(t, which):
                return sum(((p[which] >> t) & 1) << j for j, p in enumerate(pairs))
            basis = {}
            def reduce_col(x):
                for pivot in sorted(basis, reverse=True):
                    if (x >> pivot) & 1:
                        x ^= basis[pivot]
                return x
            for i in range(k, n):
                val = reduce_col(col(i, 0))
                if val:
                    basis[val.bit_length()-1] = val
            out = []
            for i in range(k):
                out.extend((reduce_col(col(i, 1)), reduce_col(col(i, 1)^col(i, 0))))
            return out


def test_sampling():
    for j, (k, s, e, count) in enumerate(((3, 3, 2, 6000), (6, 2, 3, 5000),
                                         (8, 8, 5, 4000), (4, 0, 1, 6000))):
        r1, r2 = random.Random(134+j), random.Random(679+j)
        direct_counts = np.sum([ex.zero_tests(direct(k, s, e, r1))
                                for _ in range(count)], axis=0)
        fast_counts = np.sum([ex.zero_tests(ex.axis_checks(ex.sample_checks(k, s, e, r2), k))
                              for _ in range(count)], axis=0)
        delta = max(abs(direct_counts-fast_counts))/count
        print("Sampling k=%2d s=%2d e=%2d: %s vs %s of %d, max diff %.4f"
              % (k, s, e, direct_counts, fast_counts, count, delta))
        assert delta < 5*math.sqrt(.5/count)


def test_twirling():
    # Small, independent density-matrix check of the mixed ancilla inverse map.
    H = (X+Z)/math.sqrt(2)
    S = np.diag([1, 1j])
    CX = np.eye(4)[[0, 1, 3, 2]]
    U = np.kron(CX, eye) @ tensor([H,S,H]) @ np.kron(eye, CX) @ tensor([S,H,X])
    psi = tensor([ket, ket, np.array([1., 0.])])
    out = (U@psi).reshape(4, 2)
    rec = U.conj().T @ np.kron(out@out.conj().T, eye/2) @ U
    twirl = np.zeros((8, 8), complex)
    for P in (eye, X, Y, Z):
        e = U.conj().T @ np.kron(np.eye(4), P) @ U @ psi
        twirl += np.outer(e, e.conj())/4
    assert np.max(abs(rec-twirl)) < 1e-12
    print("Erasure twirl max error %.2g" % np.max(abs(rec-twirl)))


def test_gates():
    assert len(ex.gates()) == 720
    # Check all local products of input Pauli basis vectors using an independent
    # four-bit symplectic matrix and ordinary integer matrix multiplication.
    J = np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]])
    for gate in ex.gates():
        mat4 = np.array([[(r >> j) & 1 for j in range(4)] for r in gate])
        assert np.array_equal(mat4.T @ J @ mat4 % 2, J)
    print("All 720 two-site transformations are symplectic")


def test_conditional_means():
    """Finite cross-check of Sections S4-S5, including signs and rare outcomes.

    Use 2x2 matrices to get the means of P,Q,PQ,M,PM,QM,PQM on each site.
    P,Q are anticommuting logical words with nonzero means, and M commutes
    with them. Test every such pattern with combined support seven, modulo
    permuting the sites and exchanging X with Y at any one site. The latter
    is a Clifford symmetry of |T> and only reverses the sign of some M's.
    Test both outcomes. This is a small-system check, not the general proof.
    """
    letters = "IXYZ"
    exchange = str.maketrans("XY", "YX")
    patterns = ["".join(a) for a in it.product("IXY", "IXY", letters)
                if "".join(a) != "III" and "".join(a) <= "".join(a).translate(exchange)]
    def clash(p, q):
        return int(not np.allclose(p@q, q@p))
    signbits, factors = [], []
    for triple in patterns:
        p, q, m = (pauli[a] for a in triple)
        signbits.append((clash(p, q), clash(p, m), clash(q, m)))
        factors.append([np.vdot(ket, a@ket) for a in (p, q, p@q, m, p@m, q@m, p@q@m)])
    sym = np.array(signbits, dtype=np.int8)
    coeffs = np.array(factors)
    blocks = it.combinations_with_replacement(range(len(patterns)), 7)
    checked = 0
    max_score = 0.
    for block in it.batched(blocks, 4096):
        sites = np.asarray(block)
        ok = np.all(sym[sites].sum(axis=1) % 2 == [1, 0, 0], axis=1)
        means = coeffs[sites[ok]].prod(axis=1)
        means[:, [2, 6]] *= -1j
        assert np.all(np.abs(means.imag) < 1e-12)
        # Remove low-weight terms and any dependence of the three labels.
        keep = np.all(np.abs(means) <= 2**-1.5+1e-12, axis=1)
        means = means.real[keep]
        checked += len(means)
        for sgn in (-1, 1):
            cond = (means[:, :3]+sgn*means[:, 4:])/(1+sgn*means[:, 3, None])
            max_score = max(max_score, np.abs(cond).sum(axis=1).max(initial=0.))
    assert checked > 0 and max_score <= 1+1e-12
    print("Seven-site conditional check: %d patterns x 2 outcomes, max %.9f"
          % (checked, max_score))


def check_windows():
    # Identical local histories must yield the same two zero-measurement tests.
    for n, e in ((12, 4), (24, 9), (48, 17)):
        times = (0, 1, 2, n//2, n, 2*n)
        job = (n, e, times, 16, 19161+n)
        a, b = ex.local_job(job), window.run_join(job)
        for i, t in enumerate(times):
            assert [a[i]["exact"], a[i]["mixed"]] == b[t][:2]
    def parse(name):
        with (HERE/"data"/name).open(encoding="utf-8") as f:
            return [{key:int(val) for key,val in row.items()
                     if key not in ("offset","mean_leading","poisson_finite")}
                    for row in csv.DictReader(f)]
    global_data = parse("global_window.csv")
    local_data = parse("joining_window.csv")
    for row in global_data + local_data:
        assert 0 <= row["exact"] <= row["mixed"] <= row["constructive_one"] <= row["samples"]
        assert row["r"] == 2*row["e"]-row.get("s", row["k"])
        if "triangles" in row:
            assert row["triangles"] <= row["constructive_one"] <= row["triangles"]+row["mixed"]
        else:
            assert abs(row["r"]-2*math.log2(row["k"])-0.830075) < 1e-6
    assert len(global_data) == 33 and len(local_data) == 45
    for n, counts in [(48, (105,1158,68,1019)), (96, (30,1364,20,1358)),
                      (192, (16,1547,18,1565))]:
        x, = (z for z in local_data if z["n"] == z["t"] == n)
        y, = (z for z in global_data if z["k"]*2 == n and z["e"] == x["e"])
        assert x["samples"] == y["samples"] == 2048
        assert (x["mixed"],x["constructive_one"],y["mixed"],y["constructive_one"]) == counts
    print("Window tables and matched histories PASS")


def check_csv():
    with (HERE/'data'/'global.csv').open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        assert 0 <= int(row["exact"]) <= int(row["mixed"]) <= int(row["samples"])
        assert int(row["r"]) == 2*int(row["e"])-int(row["s"])
        if row["constructive_one"]:
            assert int(row["mixed"]) <= int(row["constructive_one"]) <= int(row["samples"])
    selected = [tuple(int(a[f]) for f in ("e","samples","exact","mixed","constructive_one"))
                for a in rows if a["k"] == "64" and 36 <= int(a["e"]) <= 40]
    assert selected == [(36,4096,1,1583,4096), (37,4096,0,511,4096), (38,4096,0,92,4077),
                        (39,4096,0,13,502), (40,4096,0,0,10)]
    with (HERE/'data'/'joining.csv').open(encoding="utf-8") as f:
        local = list(csv.DictReader(f))
    assert tuple(int(x['t']) for x in local) == ex.TIMES
    assert int(local[0]["exact"]) == int(local[0]["samples"])
    assert all(0 <= int(x["exact"]) <= int(x["mixed"]) <= int(x["samples"]) for x in local)
    for row in local:
        d = {a:int(b) for a,b in row.items()}
        assert max(d["left"], d["right"]) <= d["either"] <= d["left"] + d["right"]
        assert d["mixed"] - d["either"] == d["joint_only"]
        assert d["joint_only"] - d["exact"] <= d["joint_without_exact"] <= d["joint_only"]
        for ctrl in ("center", "edge"):
            assert d["mixed"] - d[ctrl] == d["split_over_"+ctrl] - d[ctrl+"_over_split"]
            assert d[ctrl+"_exact"] <= d[ctrl] <= d["samples"]
        if d["t"] == 128:
            fields = ("samples mixed left right joint_without_exact center edge "
                      "split_over_center center_over_split split_over_edge edge_over_split")
            assert tuple(d[k] for k in fields.split()) == (2048,1600,0,0,1574,1601,2040,335,336,7,447)
    print("Tables: %d global settings, %d local times" % (len(rows), len(local)))


if __name__ == "__main__":
    assert __debug__, "Please run without -O to retain all checks."
    triangle_matrix()
    test_twirling()
    test_gates()
    test_search()
    test_conditional_means()
    test_sampling()
    check_csv()
    check_windows()
    print("PASS")

