"""Checks for Sections 8-10 (orbits of S_N^+ on vectors).

- Lemma 8.3: 1 - E_i = c_m S_i^* S_i and sum_i E_i = (N - c_m) 1 on H_m.
- Lemma 8.4: the slice inequality ||(Q x 1)v||^2 >= (1 - 2/(N-2)) ||v||^2 on K_n,
  computed as a generalized eigenvalue (N=5,6, several patterns, n=2,3,4).
- Lemma 8.2: the trace identity, tested in the Pauli model of S_4^+ (noncommutative).
- Theorem 9.2: the diagonal balanced points of size d, balance + generation of S_N.
- 9.5: affine hyperplanes of F_2^l, and the same with a Hadamard matrix
  of order 12 (Paley), giving commuting points of size 2(N-1) balanced up to order 2.
- Theorem 10.2 at N=4: irreducibility of the first 2 columns in the Pauli model,
  irreducibility of the plane restrictions, and the SIC configuration (overlaps 1/3).
"""
# Keep each standalone check on a single BLAS thread.
import os
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run these checks without Python's -O option.")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np, itertools
from math import gcd
from scipy.linalg import null_space, orth
from functools import reduce

def Hspace(N, m):
    if m == 0: return np.ones((1, 1))
    cons = []
    for k in range(m):           # sums in index k vanish
        cons.append(np.kron(np.kron(np.eye(N**k), np.ones((1, N))), np.eye(N**(m - k - 1))))
    for k in range(m - 1):       # entries vanish when indices k, k+1 agree
        D = np.zeros((N, N*N))
        for i in range(N): D[i, i*N + i] = 1
        cons.append(np.kron(np.kron(np.eye(N**k), D), np.eye(N**(m - k - 2))))
    return null_space(np.vstack(cons))

def P(Q): return Q @ Q.conj().T

# Lemma 8.3
for N in [4, 5, 6]:
    c = N/(N - 1)
    for m in range(1, 4):
        H = Hspace(N, m)
        Es = []
        for i in range(N):
            S = np.kron(np.eye(N)[i:i+1, :], np.eye(N**(m - 1))) @ H     # slice, on H coords
            K = null_space(S); E = K @ K.T
            assert np.allclose(np.eye(H.shape[1]) - E, c*S.T @ S, atol=1e-9), (N, m, i)
            Es.append(E)
        assert np.allclose(sum(Es), (N - c)*np.eye(H.shape[1]), atol=1e-9)
        c = 1/(1 - 1/(N - c))
print("Lemma 8.3 verified for N=4,5,6, m=1,2,3")

def Kn(N, classes, n):
    W = np.zeros((N, len(classes)))
    for a, C in enumerate(classes): W[list(C), a] = 1
    W0 = orth((np.eye(N) - np.ones((N, N))/N) @ W)
    T = reduce(np.kron, [W0]*n)
    return orth(P(Hspace(N, n)) @ T)

def slice_ratio(N, classes, n):
    K = Kn(N, classes, n)
    assert K.shape[1] > 0
    e = np.zeros(N); e[0] = 1/np.sqrt(2); e[1] = -1/np.sqrt(2)
    Q = np.zeros((N, N)); Q[0, 0] = Q[1, 1] = 1
    ee = np.outer(e, e)
    A = K.T @ np.kron(np.kron(ee, Q), np.eye(N**(n - 2))) @ K
    B = K.T @ np.kron(ee, np.eye(N**(n - 1))) @ K
    # min of x^T A x / x^T B x over supp(B)
    w, U = np.linalg.eigh(B); keep = w > 1e-10
    assert np.any(keep)
    Bh = U[:, keep] @ np.diag(w[keep]**-0.5)
    return np.linalg.eigvalsh(Bh.T @ A @ Bh).min()

for N, classes in [(5, [(0, 1), (2, 3, 4)]), (5, [(0, 1), (2,), (3,), (4,)]),
                   (5, [(0, 1), (2, 3), (4,)]), (6, [(0, 1), (2, 3), (4, 5)]),
                   (6, [(0, 1, 2), (3, 4, 5)]), (6, [(0, 1), (2,), (3,), (4,), (5,)])]:
    for n in [2, 3, 4]:
        r = slice_ratio(N, classes, n)
        assert r >= 1 - 2/(N - 2) - 1e-9
        print(f"Lemma 8.4 N={N} classes={classes} n={n}: min ratio {r:.4f} >= {1 - 2/(N - 2):.4f}")

# Pauli model of S_4^+
def qmul(a, b):
    a0, a1, a2, a3 = a; b0, b1, b2, b3 = b
    return np.array([a0*b0 - a1*b1 - a2*b2 - a3*b3, a0*b1 + a1*b0 + a2*b3 - a3*b2,
                     a0*b2 - a1*b3 + a2*b0 + a3*b1, a0*b3 + a1*b2 - a2*b1 + a3*b0])
cs = [np.eye(4)[k] for k in range(4)]
def pauli(g):
    u = [[None]*4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            x = qmul(qmul(cs[i], g), cs[j]); u[i][j] = np.outer(x, x)
    return u
rng = np.random.default_rng(7)
g = rng.normal(size=4); g /= np.linalg.norm(g); u = pauli(g)
for i in range(4):
    assert np.allclose(sum(u[i][j] for j in range(4)), np.eye(4))
    assert np.allclose(sum(u[j][i] for j in range(4)), np.eye(4))

# Lemma 8.2 in the Pauli model (tracial state = normalized trace at a random g)
def lemma82(classes, n):
    N = 4; K = Kn(N, classes, n)
    xi = K @ rng.normal(size=K.shape[1]); xi /= np.linalg.norm(xi)
    X = xi.reshape(N*N, -1); R = X @ X.T          # density on first 2 legs (real)
    d = np.array([[R[p*N + q, p*N + q] for q in range(N)] for p in range(N)])
    gg = rng.normal(size=4); gg /= np.linalg.norm(gg); uu = pauli(gg)
    trn = lambda M: np.trace(M)/4
    err = 0
    for i in range(N):
        for j in range(N):
            lhs = 0
            for p, q, l, t in itertools.product(range(N), repeat=4):
                if abs(R[p*N + q, l*N + t]) < 1e-14: continue
                lhs += R[p*N + q, l*N + t]*trn(uu[i][p] @ uu[j][q] @ uu[j][t] @ uu[i][l])
            rhs = sum(d[p, q]*trn(uu[i][p] @ uu[j][q]) for p in range(N) for q in range(N))
            err = max(err, abs(lhs - rhs))
    return err
for classes in [[(0, 1), (2,), (3,)], [(0, 1), (2, 3)]]:
    for n in [2, 3]:
        if Kn(4, classes, n).shape[1] == 0: continue
        e = lemma82(classes, n)
        assert e < 1e-10
        print(f"Lemma 8.2 (Pauli model) classes={classes} n={n}: max discrepancy {e:.1e}")

# Theorem 9.2 constructions
def closure_is_SN(N, gens):
    gens = [tuple(g) for g in gens]; seen = {tuple(range(N))}; frontier = [tuple(range(N))]
    while frontier:
        new = []
        for p in frontier:
            for s in gens:
                q = tuple(s[p[k]] for k in range(N))
                if q not in seen: seen.add(q); new.append(q)
        frontier = new
    return len(seen) == np.prod(range(1, N + 1))

def construction(sizes):
    N = sum(sizes); m = reduce(gcd, sizes); d = N//m
    classes = []; start = 0
    for n_ in sizes: classes.append(list(range(start, start + n_))); start += n_
    if m == 1:
        perms = [[(k + t) % N for k in range(N)] for t in range(d)]
    else:
        blocks = [list(range(b*m, (b + 1)*m)) for b in range(d)]
        marked = [B[0] for B in blocks]
        Bp = [[x for x in blocks[j] if x != marked[j]] + [marked[(j + 1) % d]] for j in range(d)]
        perms = []
        for t in range(d):
            g = [None]*N
            for j in range(d):
                for a, b in zip(blocks[j], Bp[(j + t) % d]): g[a] = b
            perms.append(g)
    cls = {x: a for a, C in enumerate(classes) for x in C}
    # balance: each index i receives class a exactly n_a/m times (i = g(j), class of j)
    for i in range(N):
        cnt = [0]*len(sizes)
        for g in perms: cnt[cls[g.index(i)]] += 1
        assert cnt == [n_//m for n_ in sizes], (sizes, i, cnt)
    within = []
    for C in classes:
        for a, b in zip(C, C[1:]):
            t = list(range(N)); t[a], t[b] = t[b], t[a]; within.append(t)
    return d, closure_is_SN(N, perms + within)

for sizes in [(2, 2), (2, 1, 1), (3, 1), (4, 2), (2, 2, 2), (3, 2, 1), (4, 1, 1), (2, 2, 4),
              (3, 3), (6, 2), (2, 1, 1, 1, 1), (4, 4)]:
    d, ok = construction(sizes)
    assert ok
    print(f"Thm 9.2 pattern {sizes}: diagonal point of size d={d} balanced, generates S_N together with within-class permutations")

# 9.5: hyperplanes of F_2^l, and Hadamard of order 12
def check_sets(N, sets):
    K = len(sets)
    assert K == 2*(N-1) and all(len(S) == N//2 for S in sets)
    for i in range(N): assert sum(i in S for S in sets) == K//2
    for i, j in itertools.combinations(range(N), 2):
        assert sum((i in S) and (j in S) for S in sets)*4*(N - 1) == K*(N - 2)
    return K
for l in [2, 3, 4]:
    N = 2**l; pts = list(itertools.product([0, 1], repeat=l)); sets = []
    for a in pts[1:]:
        for c in [0, 1]:
            sets.append({k for k, x in enumerate(pts) if (np.dot(a, x) % 2) == c})
    print(f"9.5: N={N}: {check_sets(N, sets)} = 2(N-1) hyperplanes balanced up to order 2")
q = 11; QR = {(x*x) % q for x in range(1, q)}
chi = lambda x: 0 if x % q == 0 else (1 if x % q in QR else -1)
Qm = np.array([[chi(j - i) for j in range(q)] for i in range(q)])
H = np.ones((12, 12), int); H[1:, 1:] = Qm + np.eye(q, dtype=int); H[1:, 0] = -1
assert np.array_equal(H @ H.T, 12*np.eye(12, dtype=int))
sets = []
for row in H[1:]:
    sets.append({k for k in range(12) if row[k] == 1}); sets.append({k for k in range(12) if row[k] == -1})
print(f"9.5: N=12 (Paley Hadamard): {check_sets(12, sets)} = 2(N-1) sets balanced up to order 2")

# Theorem 10.2 at N = 4
def alg_dim(gens):
    n = gens[0].shape[0]; basis = [np.eye(n)]
    def add(M, B):
        V = np.array([b.ravel() for b in B] + [M.ravel()])
        return np.linalg.matrix_rank(V, tol=1e-8) > len(B)
    changed = True
    while changed:
        changed = False
        for X in list(basis):
            for G in gens:
                M = X @ G
                if add(M, basis): basis.append(M); changed = True
    return len(basis)
g = rng.normal(size=4); g /= np.linalg.norm(g); u = pauli(g)
dim = alg_dim([u[i][j] for i in range(4) for j in range(2)])
assert dim == 16
print("Thm 10.2: dim of algebra generated by first 2 columns (Pauli, random g):", dim)
# plane model: right multiplication by c2 = i, eigenspaces +-i
Rc2 = np.array([qmul(cs[k], cs[1]) for k in range(4)]).T        # x -> x c2
w, Vv = np.linalg.eig(Rc2.astype(complex))
for sgn in [1j, -1j]:
    E = orth(Vv[:, np.isclose(w, sgn)])
    planes = [E.conj().T @ (u[i][0] + u[i][1]) @ E for i in range(4)]
    assert all(np.isclose(np.trace(p), 1) and np.allclose(p, p @ p)
               and np.allclose(p, p.conj().T) for p in planes)
    dim = alg_dim(planes)
    assert dim == 4
    print(f"  plane restriction (eigenvalue {sgn}): rank one projections generate algebra of dim", dim)
# SIC: choose g with g c2 g^{-1} = (i+j+k)/sqrt3
target = np.array([0, 1, 1, 1])/np.sqrt(3); a = np.array([0, 1, 0, 0.])
axis = np.cross(a[1:], target[1:]); ang = np.arccos(a[1:] @ target[1:]); axis /= np.linalg.norm(axis)
g = np.concatenate([[np.cos(ang/2)], np.sin(ang/2)*axis]); u = pauli(g)
gi = g*np.array([1, -1, -1, -1])
assert np.allclose(qmul(qmul(g, cs[1]), gi), target)
E = orth(Vv[:, np.isclose(w, 1j)])
Ps = [E.conj().T @ (u[i][0] + u[i][1]) @ E for i in range(4)]
ov = [[np.trace(Ps[i] @ Ps[j]).real for j in range(4)] for i in range(4)]
assert np.allclose(ov, (2*np.eye(4) + np.ones((4, 4)))/3, rtol=0, atol=1e-10)
assert np.allclose(sum(Ps), 2*np.eye(2))
print("  SIC check: squared overlaps of the 4 lines =", np.round(ov, 4).tolist())
