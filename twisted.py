"""Checks for Sections 11-12 (twisted rotations, Clifford evaluations).

- the Clifford evaluation u_ij -> g_ij c_i d_j satisfies the twisted relations
  (anticommutation in rows and columns, commutation otherwise, orthogonality);
- the products c_i d_j generate M_d (N+s odd) or M_d + M_d (N+s even), d = 2^[(N+s-1)/2];
- Theorem 11.1: at a random rotation the orbit coordinates z_i = sum_j g_ij xi_j c_i d_j
  generate the same algebra (non flat vectors), and commute for the flat real vector;
- Proposition 11.2: block mixing of the first k rows gives irreducible dimension
  2^[(k+t_k-1)/2];
- Theorem 12.2: rotation in a coordinate plane splits into blocks of size 2 on which the
  plane products are traceless, while an active diagonal coordinate is a nonzero scalar.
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

X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1., -1]).astype(complex)
def kronl(ms):
    out = np.eye(1, dtype=complex)
    for m in ms: out = np.kron(out, m)
    return out
def clifford(n):
    m = (n + 1)//2; gens = []
    for k in range(n):
        q, r = divmod(k, 2)
        gens.append(kronl([Z]*q + [X if r == 0 else Y] + [np.eye(2)]*(m - q - 1)))
    return gens, 2**m
def families(N, s):
    c, a = clifford(N); d, b = clifford(s)
    return [np.kron(x, np.eye(b)) for x in c], [np.kron(np.eye(a), y) for y in d]

def algebra(gens, tol=1e-9):
    n = gens[0].shape[0]; B = [np.eye(n).ravel()/np.sqrt(n)]
    def add(M):
        v = M.ravel().astype(complex)
        for b in B: v = v - np.vdot(b, v)*b
        nv = np.linalg.norm(v)
        if nv > tol*max(1, np.linalg.norm(M)):
            B.append(v/nv); return True
        return False
    frontier = [np.eye(n)]
    while frontier:
        new = []
        for M in frontier:
            for G in gens:
                P = M @ G
                if add(P): new.append(P)
        frontier = new
    Bm = [b.reshape(n, n) for b in B]
    # center dimension
    Cs = []
    for i in range(len(Bm)):
        Cs.append(np.concatenate([(Bm[i] @ G - G @ Bm[i]).ravel() for G in gens]))
    Cmat = np.array(Cs).T
    cdim = len(Bm) - np.linalg.matrix_rank(Cmat, tol=1e-8)
    return len(Bm), cdim

def rot(n, rng):
    Q, R = np.linalg.qr(rng.normal(size=(n, n))); return Q*np.sign(np.diag(R))

rng = np.random.default_rng(11)
for N, s in [(2, 2), (3, 2), (3, 3), (4, 3), (4, 4)]:
    c, d = families(N, s); g = rot(N, rng)
    u = [[g[i, j]*c[i] @ d[j] for j in range(s)] for i in range(N)]
    for (i, j), (k, l) in itertools.product(itertools.product(range(N), range(s)), repeat=2):
        A, B = u[i][j], u[k][l]
        if (i, j) == (k, l): continue
        if i == k or j == l: assert np.allclose(A @ B, -B @ A)
        else: assert np.allclose(A @ B, B @ A)
    for i, k in itertools.product(range(N), repeat=2):
        if s == N: assert np.allclose(sum(u[i][j] @ u[k][j] for j in range(N)), (i == k)*np.eye(c[0].shape[0]))
    for j, k in itertools.product(range(s), repeat=2):
        assert np.allclose(sum(u[i][j] @ u[i][k] for i in range(N)), (j == k)*np.eye(c[0].shape[0]))
    dim, cdim = algebra([c[i] @ d[j] for i in range(N) for j in range(s)])
    dd = 2**((N + s - 1)//2)
    expect = (dd*dd, 1) if (N + s) % 2 else (2*dd*dd, 2)
    assert (dim, cdim) == expect, (N, s, dim, cdim)
    # Theorem 11.1: random g, non flat xi
    xi = np.abs(rng.normal(size=s)); xi /= np.linalg.norm(xi)
    z = [sum(g[i, j]*xi[j]*c[i] @ d[j] for j in range(s)) for i in range(N)]
    assert algebra(z) == expect
    print(f"N={N} s={s}: c_i d_j algebra dim {dim}, center dim {cdim} (d={dd}); "
          f"orbit coordinates generate the same at random g")
# flat real vector: commutative cube
for N in [2, 3, 4]:
    c, d = families(N, N); g = rot(N, rng); xi = np.ones(N)/np.sqrt(N)
    z = [sum(g[i, j]*xi[j]*c[i] @ d[j] for j in range(N)) for i in range(N)]
    assert all(np.allclose(a @ b, b @ a) for a in z for b in z)
    assert all(np.allclose(a @ a, np.eye(a.shape[0])/N) for a in z)
print("flat real vector: coordinates commute and square to 1/N (ordinary cube)")

# Proposition 11.2: dimension of irreducibles for block mixing of the first k rows
def irr_dim(gens):
    dim, cdim = algebra(gens)
    return int(round(np.sqrt(dim/cdim)))   # equal block sizes in all cases here
for N, xi in [(4, [3, 2, 1, 1]), (4, [3, 2, 1, 0]), (5, [4, 3, 2, 1, 1]), (3, [2, 1, 0])]:
    xi = np.array(xi, float); xi /= np.linalg.norm(xi); s = int((xi > 0).sum())
    c, d = families(N, s); dims = []
    for k in range(1, N + 1):
        g = np.eye(N); g[:k, :k] = rot(k, rng)
        z = [sum(g[i, j]*xi[j]*c[i] @ d[j] for j in range(s)) for i in range(N)]
        z = [x for x in z if np.linalg.norm(x) > 1e-12]
        tk = int((xi[:k] > 0).sum())
        dims.append((irr_dim(z), 2**((k + tk - 1)//2)))
    assert all(a == b for a, b in dims), dims
    print(f"Prop 11.2: N={N}, xi={np.round(xi, 3)}: irreducible dims along the mixing", [a for a, b in dims])

# Theorem 12.2: plane rotation blocks
for N in [3, 4]:
    c, d = families(N, N); th = 0.7
    h = np.eye(N); h[0, 0] = h[1, 1] = np.cos(th); h[0, 1] = -np.sin(th); h[1, 0] = np.sin(th)
    u = [[h[i, j]*c[i] @ d[j] for j in range(N)] for i in range(N)]
    plane = [u[a][b]/h[a,b] for a in range(2) for b in range(2)]
    diag = [u[i][i] for i in range(2, N)]
    # joint eigenspaces of the commuting diagonal symmetries and the plane centre
    gens = plane + diag
    dim, cdim = algebra(gens)
    assert dim == cdim*4      # blocks of size 2
    # in each block: plane products traceless; diagonal symmetries scalar +-1
    w, V = np.linalg.eigh(sum((k + 1.3)*D for k, D in enumerate(diag)) + 0.123*(c[0] @ c[1] @ d[0] @ d[1]))
    assert len(np.unique(np.round(w, 8))) == cdim
    for val in np.unique(np.round(w, 8)):
        E = V[:, np.isclose(w, val)]
        for P_ in plane: assert abs(np.trace(E.conj().T @ P_ @ E)) < 1e-9
        for D in diag:
            DD = E.conj().T @ D @ E; assert np.allclose(DD, DD[0, 0]*np.eye(E.shape[1])) and abs(abs(DD[0, 0]) - 1) < 1e-9
print("Thm 12.2: plane rotation evaluation splits into size 2 blocks; plane products traceless, "
      "diagonal symmetries = +-1 on each block")
