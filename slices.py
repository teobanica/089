"""Checks for Section 5 (free rectangular orbits), O_d^+ / alternating runs of U_d^+.

- Jones-Wenzl projections p_n on (C^d)^{otimes n}, built as the common kernel of the
  adjacent cup contractions; dimensions D_n and the recursion p_j = 1 - c_j C_j C_j^*.
- Lemma 5.2, key step: on p_n(W^{otimes n}) (W = first r coordinates, e = e_d) the
  operator  ee^* x ee^* x 1 - (1/2) ee^* x 1  is positive, i.e. B >= A/2.
- Lemma 5.2: the trace norm discrepancy for pure inputs (sanity check of 1/(6d)).
- Proposition 5.5: the compressed length 4 tensors lie in span{p2, vv^*, p2(RxR)p2,
  p2(Rx1)p2}, act by scalars on the 5 summands, with V x W and H_2(V) tied.
- The half rank exchange: a permutation swapping W and V fixes the length 4 column.
"""
# Keep each standalone check on a single BLAS thread.
import os
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run these checks without Python's -O option.")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.linalg import null_space, orth

def jw(d, n):
    """orthonormal basis (columns) of H_n inside (C^d)^n."""
    if n == 0: return np.ones((1, 1))
    if n == 1: return np.eye(d)
    Om = np.eye(d).reshape(d*d)
    rows = []
    for k in range(n - 1):
        M = np.kron(np.kron(np.eye(d**k), Om[None, :]), np.eye(d**(n - k - 2)))
        rows.append(M)
    return null_space(np.vstack(rows))

def proj(Q): return Q @ Q.conj().T

# dimensions and recursion constant
for d in [2, 3, 4]:
    D = [1, d]
    for j in range(2, 6): D.append(d*D[-1] - D[-2])
    for n in range(1, 6):
        assert jw(d, n).shape[1] == D[n]
    # recursion p_j = 1 - c_j C_j C_j^* on C^d x H_{j-1}
    for j in range(2, 6):
        Hj1 = jw(d, j - 1); Hj2 = jw(d, j - 2)
        P1 = np.kron(np.eye(d), proj(Hj1))
        C = P1 @ np.kron(np.eye(d).reshape(d*d, 1), np.eye(d**(j - 2))) @ Hj2
        c = D[j - 2]/D[j - 1]
        lhs = proj(jw(d, j)); rhs = P1 - c*C @ C.conj().T
        assert np.allclose(lhs, rhs, atol=1e-9), (d, j)
print("JW dimensions and recursion p_j = 1 - c_j C_j C_j^* verified (d=2,3,4, j=2..5)")

def slice_check(d, r, n):
    Hn = jw(d, n); P = proj(Hn)
    Wb = np.eye(d)[:, :r]
    # basis of p_n(W^n)
    WW = Wb
    for _ in range(n - 1): WW = np.kron(WW, Wb)
    S = orth(P @ WW)
    e = np.zeros(d); e[d - 1] = 1; ee = np.outer(e, e)
    X = np.kron(np.kron(ee, ee), np.eye(d**(n - 2))) - 0.5*np.kron(ee, np.eye(d**(n - 1)))
    m = np.linalg.eigvalsh(S.conj().T @ X @ S).min()
    # pure-state trace distances on first 2 legs
    p2 = proj(jw(d, 2)); target = p2/(d*d - 1)
    rng = np.random.default_rng(0); best = 9
    for _ in range(300):
        x = S @ (rng.normal(size=S.shape[1]) + 1j*rng.normal(size=S.shape[1]))
        x /= np.linalg.norm(x)
        X2 = x.reshape(d*d, -1); rho = X2 @ X2.conj().T
        best = min(best, np.abs(np.linalg.eigvalsh(rho - target)).sum())
    return S.shape[1], m, best

for d in [3, 4]:
    for r in range(1, d):
        for n in range(2, 6):
            dim, m, best = slice_check(d, r, n)
            assert m > -1e-10
            assert best >= 1/(6*d)
            print(f"d={d} r={r} n={n}: dim p_n(W^n)={dim:3d}, min eig(B-A/2)={m:+.4f}, "
                  f"min sampled ||rho-p2/dim||_1={best:.3f} >= 1/(6d)={1/(6*d):.3f}")

# d = 2, r = 1: B = ab/(n(n-1)) for e = e_2 on the first two legs
for n in range(2, 7):
    Hn = jw(2, n)
    v = np.array([1., 0])
    for _ in range(n - 1): v = np.kron(v, np.array([1., 0]))
    x = proj(Hn) @ v; x /= np.linalg.norm(x)
    rho = x.reshape(4, -1); rho = rho @ rho.conj().T
    B = rho[3, 3].real; a, b = (n + 1)//2, n//2
    assert B > 0.25 and np.isclose(B, a*b/(n*(n - 1))), (n, B)
print("d=2: B = ab/[n(n-1)] > 1/4 verified for n=2..6")

# Proposition 5.5 span / summand claims
def check_55(d, r):
    p2 = proj(jw(d, 2)); P4 = proj(jw(d, 4))
    R = np.diag([1.]*r + [0.]*(d - r))
    OmW = np.zeros(d*d);
    for i in range(r): OmW[i*d + i] = 1
    Om = np.eye(d).reshape(d*d)
    v = p2 @ OmW
    t1 = np.kron(OmW, OmW)
    t2 = np.zeros(d**4)
    for i in range(r):
        for j in range(r):
            t2[((i*d + j)*d + j)*d + i] = 1
    def as_matrix(t):
        # legs (i,j,l,k) -> A_{ij,kl}
        T = t.reshape(d, d, d, d)          # T[i,j,l,k]
        return T.transpose(0, 1, 3, 2).reshape(d*d, d*d)
    As = [as_matrix(P4 @ t1), as_matrix(P4 @ t2)]
    span = [p2, np.outer(v, v), p2 @ np.kron(R, R) @ p2, p2 @ np.kron(R, np.eye(d)) @ p2]
    Sp = np.array([s.reshape(-1) for s in span]).T
    for A in As:
        coef, res, *_ = np.linalg.lstsq(Sp, A.reshape(-1), rcond=None)
        assert np.linalg.norm(Sp @ coef - A.reshape(-1)) < 1e-9
    # summands
    Wb = np.eye(d)[:, :r]; Vb = np.eye(d)[:, r:]
    def sub(X, Y): return np.kron(X, Y)
    H2W = orth((np.eye(d*d) - np.outer(OmW, OmW)/max(r, 1)) @ sub(Wb, Wb)) if r > 1 else np.zeros((d*d, 0))
    OmV = Om - OmW
    H2V = orth((np.eye(d*d) - np.outer(OmV, OmV)/(d - r)) @ sub(Vb, Vb)) if d - r > 1 else np.zeros((d*d, 0))
    summands = {"Cv": (v/np.linalg.norm(v))[:, None], "H2(W)": H2W, "WxV": sub(Wb, Vb),
                "VxW": sub(Vb, Wb), "H2(V)": H2V}
    tot = sum(Q.shape[1] for Q in summands.values()); assert tot == d*d - 1
    table = {}
    for name, M in zip(["p2", "vv*", "RxR", "Rx1"], span):
        row = []
        for sn, Q in summands.items():
            if Q.shape[1] == 0: row.append(None); continue
            MQ = M @ Q; c = (Q.conj().T @ MQ)
            assert np.allclose(MQ, Q @ c) and np.allclose(c, c[0, 0]*np.eye(Q.shape[1]))
            row.append(float(c[0, 0].real))
        table[name] = [None if z is None else round(z, 4) for z in row]
        if row[3] is not None and row[4] is not None: assert np.isclose(row[3], row[4], rtol=0, atol=1e-9)
    return table

for d, r in [(3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 2)]:
    t = check_55(d, r)
    print(f"Prop 5.5 d={d} r={r}: span claim OK; scalars on (Cv,H2W,WxV,VxW,H2V):", t)

# half rank exchange: permutation swapping W and V fixes p4(OmW x OmW)
for r in [1, 2]:
    d = 2*r; P4 = proj(jw(d, 4))
    perm = np.zeros((d, d))
    for i in range(d): perm[(i + r) % d, i] = 1
    OmW = np.zeros(d*d)
    for i in range(r): OmW[i*d + i] = 1
    x = P4 @ np.kron(OmW, OmW)
    A4 = np.kron(np.kron(perm, perm), np.kron(perm, perm))
    assert np.allclose(A4 @ x, x) and np.linalg.norm(x) > 1e-6
    v = proj(jw(d, 2)) @ OmW
    assert np.allclose(np.kron(perm, perm) @ v, -v)
print("half rank exchange: length 2 column sent to its negative, length 4 column fixed (r=1,2)")
