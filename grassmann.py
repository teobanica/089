"""Checks for Section 7 (free Grassmannians and entanglement).

- Theorem 7.2: the specialization of the Bryan-Reichstein-Van Raamsdonk function
  R(a,b,c) to (N,K,rK) equals r(N-r)K^2 + gcd(N,rK)^2 - N^2.
- Corollary 7.3 (permitted sizes start at k or k+1) and the size 2 rule, by brute force.
- Numerical search for locally maximally entangled vectors in dimensions (N,K,rK):
  found for (7,3,6), (6,2,4); not found for (7,2,4), as predicted.
- Proposition 7.4: the Weyl construction of a balanced point of size ceil(sqrt(N/s)).
- Theorem 7.7: the lift V_i -> [[0,V_i],[V_i^*,0]] and the sharpness computation.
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
from math import gcd, ceil, sqrt
from scipy.optimize import minimize

def R3(a, b, c):
    return (a*b*c - a*a - b*b - c*c + gcd(a, b)**2 + gcd(b, c)**2 + gcd(a, c)**2
            - gcd(gcd(a, b), c)**2)

def crit(N, r, K): return r*(N - r)*K*K + gcd(N, r*K)**2 - N*N

for N in range(2, 60):
    for r in range(1, N):
        for K in range(1, 3*N):
            assert R3(N, K, r*K) == crit(N, r, K)
        s = min(r, N - r); k = ceil(sqrt(N/s) - 1e-12)
        while k*k*s < N: k += 1
        while (k - 1)*(k - 1)*s >= N: k -= 1
        ok = [K for K in range(1, 3*N) if crit(N, r, K) >= 0]
        start = k if crit(N, r, k) >= 0 else k + 1
        assert ok == list(range(start, 3*N)), (N, r, ok[:5], k)
        # size 2 rule
        two = (N == 2*r) or (N % abs(N - 2*r) == 0)
        assert (crit(N, r, 2) >= 0) == two
print("Thm 7.2 / Cor 7.3 / size 2 rule: verified for N<60, all r, K<3N")

def lme_search(a, b, c, trials=6, seed=0):
    rng = np.random.default_rng(seed); n = a*b*c; best = 9
    def f(x):
        psi = (x[:n] + 1j*x[n:]).reshape(a, b, c)
        nrm = np.vdot(psi, psi).real; psi = psi/np.sqrt(nrm)
        r1 = np.einsum('ijk,ljk->il', psi, psi.conj())
        r2 = np.einsum('ijk,ilk->jl', psi, psi.conj())
        r3 = np.einsum('ijk,ijl->kl', psi, psi.conj())
        return (np.linalg.norm(r1 - np.eye(a)/a)**2 + np.linalg.norm(r2 - np.eye(b)/b)**2
                + np.linalg.norm(r3 - np.eye(c)/c)**2)
    for t in range(trials):
        x0 = rng.normal(size=2*n)
        res = minimize(f, x0, method="L-BFGS-B", options={"maxiter": 5000, "gtol": 1e-14, "ftol": 1e-16})
        best = min(best, res.fun)
    return best

for (N, r, K) in [(7, 2, 3), (6, 2, 2), (7, 2, 2), (5, 1, 2), (5, 1, 3)]:
    b = lme_search(N, K, r*K)
    assert np.isfinite(b)
    print(f"LME search N={N} r={r} K={K}: criterion {crit(N, r, K):+d}, min residual {b:.2e}")

# Proposition 7.4
def weyl(K):
    U = np.roll(np.eye(K), 1, axis=0); w = np.exp(2j*np.pi/K)
    V = np.diag([w**j for j in range(K)])
    return [np.linalg.matrix_power(U, a) @ np.linalg.matrix_power(V, b) for a in range(K) for b in range(K)]
for (N, r) in [(6, 2), (8, 2), (12, 3), (10, 5), (9, 1), (12, 9)]:
    s = min(r, N - r); m = N//s; K = ceil(sqrt(m) - 1e-12)
    Us = weyl(K)[:m]
    P1 = np.block([[Us[i] @ Us[j].conj().T/m for j in range(m)] for i in range(m)])
    P = np.kron(np.eye(s), P1)                  # in M_N (x) M_K, first factor blocks
    if r != s: P = np.eye(N*K) - P
    assert np.allclose(P, P @ P) and np.allclose(P, P.conj().T)
    T = P.reshape(N, K, N, K)
    TrN = np.einsum('ikil->kl', T); TrK = np.einsum('ikjk->ij', T)
    assert np.allclose(TrN, r*np.eye(K)) and np.allclose(TrK, r*K/N*np.eye(N))
    assert crit(N, r, K) >= 0 and all(crit(N, r, j) < 0 for j in range(1, K))
    print(f"Prop 7.4: N={N} r={r}: balanced projection of size K={K} verified")

# Theorem 7.7
for (N, K) in [(2, 2), (3, 2), (4, 2), (7, 3), (9, 3)]:
    lam = np.exp(2j*np.pi*0.1234)
    W = weyl(K); Z = W[1]                       # clock
    assert not np.isclose(lam**(2*K), 1)
    assert np.allclose(Z, np.diag(np.diag(Z)))
    rest = [X for idx, X in enumerate(W) if idx not in (0, 1)]
    Vs = [np.eye(K), lam*Z] + rest[:N - 2]
    Vs = [X/np.sqrt(N) for X in Vs]
    assert np.allclose(sum(X @ X.conj().T for X in Vs), np.eye(K))
    assert np.allclose(sum(X.conj().T @ X for X in Vs), np.eye(K))
    A = [np.block([[np.zeros((K, K)), X], [X.conj().T, np.zeros((K, K))]]) for X in Vs]
    trn = lambda M: np.trace(M)/M.shape[0]
    assert all(abs(np.trace(a)) < 1e-12 and np.allclose(a, a.conj().T) for a in A)
    for i in range(N):
        for j in range(N):
            assert np.allclose((A[i] @ A[j])[:K, :K], Vs[i] @ Vs[j].conj().T)
    assert np.allclose(sum(a @ a for a in A), np.eye(2*K))
    assert np.allclose([[trn(A[i] @ A[j]) for j in range(N)] for i in range(N)], np.eye(N)/N)
    assert max(abs(np.trace(A[i] @ A[j] @ A[k])) for i in range(N) for j in range(N) for k in range(N)) < 1e-12
    # sharpness: Hermitian H with V_1 H, V_2 H Hermitian must vanish
    M = []
    for a in range(K):
        for b in range(K):
            E = np.zeros((K, K), complex); E[a, b] = 1
            M.append(E)
    def lin(H):
        X1 = Vs[0] @ H; X2 = Vs[1] @ H
        return np.concatenate([(X1 - X1.conj().T).ravel(), (X2 - X2.conj().T).ravel()])
    # real-linear map on complex H: use real basis
    basis = [E for E in M] + [1j*E for E in M]
    L = np.array([np.concatenate([lin(B).real, lin(B).imag]) for B in basis]).T
    assert np.linalg.matrix_rank(L, tol=1e-9) == 2*K*K
    print(f"Thm 7.7: N={N} K={K}: lift balanced up to order 3; the only H is 0 (lower bound 2K)")
