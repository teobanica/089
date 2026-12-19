"""Checks for Section 3 (three real spheres).

- Proposition 3.3: constructs, for every admissible (N,K), an orthonormal family of
  N traceless Hermitian KxK matrices (normalized trace) with sum of squares N*1,
  following the Weyl / angular momentum recipe of the paper, and checks it.
- The formula for kappa in Theorem 3.1 against the admissibility criterion.
- Lemma 3.2: the half-liberated constructions (balance on V_2, stationary size 2N).
- Theorem 3.4: the even size construction balanced on V_3.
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

def tr(A): return np.trace(A).real / A.shape[0]

def weyl(K):
    U = np.roll(np.eye(K), 1, axis=0)            # U e_j = e_{j+1}
    w = np.exp(2j*np.pi/K)
    V = np.diag([w**j for j in range(K)])
    return {(a, b): np.linalg.matrix_power(U, a) @ np.linalg.matrix_power(V, b)
            for a in range(K) for b in range(K)}

def hermitian_pairs(K, allowed_a=None):
    """Weyl pairs -> 2 Hermitian matrices each; fixed labels -> 1 symmetry each."""
    W = weyl(K); seen = set(); pairs = []; fixed = []
    for (a, b) in W:
        if (a, b) == (0, 0) or (a, b) in seen: continue
        if allowed_a is not None and a not in allowed_a: continue
        m = ((-a) % K, (-b) % K); seen |= {(a, b), m}
        X = W[(a, b)]
        if m == (a, b):
            Y = X @ X                      # scalar
            lam = Y[0, 0]; mu = np.sqrt(np.conj(lam))
            fixed.append(mu * X)
        else:
            pairs.append(((X + X.conj().T)/np.sqrt(2), (X - X.conj().T)/(1j*np.sqrt(2))))
    return pairs, fixed

def angular(K):
    j = (K - 1)/2; ms = np.arange(-j, j + 1)
    J3 = np.diag(ms).astype(complex)
    L = np.zeros((K, K), complex)
    for idx, m in enumerate(ms[:-1]):
        L[idx + 1, idx] = np.sqrt((j - m)*(j + m + 1))
    J1 = (L + L.conj().T)/2; J2 = (L - L.conj().T)/(2j)
    c = np.sqrt(j*(j + 1)/3)
    return [J1/c, J2/c, J3/c]

def complement(fam, K):
    """orthonormal basis of the traceless Hermitian complement of span(fam)."""
    basis = []
    for p in range(K):
        for q in range(K):
            E = np.zeros((K, K), complex)
            if p == q:
                if p == K - 1: continue
                E[p, p] = 1; E[K-1, K-1] = -1
            elif p < q: E[p, q] = E[q, p] = 1
            else: E[p, q] = 1j; E[q, p] = -1j
            basis.append(E)
    cur = [B for B in fam]
    out = []
    for E in basis:
        X = E.copy()
        for B in cur + out:
            X = X - tr(X @ B) * B
        n = np.sqrt(tr(X @ X))
        if n > 1e-9:
            out.append(X/n)
    return out

def family(N, K):
    pairs, fixed = hermitian_pairs(K)
    if K % 2 == 0:
        fam = []
        for P in pairs:
            if len(fam) + 2 <= N: fam += list(P)
        for F in fixed:
            if len(fam) < N: fam.append(F)
        return fam if len(fam) == N else None
    # odd K
    if N % 2 == 0:
        fam = [B for P in pairs[:N//2] for B in P]
        return fam
    if 3 <= N <= 3 + K*(K - 3):
        allowed = set(range(2, K - 1))
        p2, _ = hermitian_pairs(K, allowed_a=allowed)
        fam = angular(K) + [B for P in p2[:(N - 3)//2] for B in P]
        return fam
    if 3*K - 4 <= N <= K*K - 4:
        small = family(K*K - 1 - N, K)
        return complement(small, K)
    return None

def check(fam, N, K):
    G = np.array([[tr(A @ B) for B in fam] for A in fam])
    ok1 = np.allclose(G, np.eye(N), atol=1e-9)
    ok2 = all(abs(np.trace(A)) < 1e-9 and np.allclose(A, A.conj().T) for A in fam)
    S = sum(A @ A for A in fam)
    ok3 = np.allclose(S, N*np.eye(K), atol=1e-8)
    return ok1 and ok2 and ok3

def admissible(N, K):
    return N <= K*K - 1 and not (K % 2 == 1 and N == K*K - 2) and not (K % 2 == 1 and N == 1)

count = 0
for K in range(2, 8):
    for N in range(1, K*K):
        if not admissible(N, K): continue
        fam = family(N, K)
        assert fam is not None and len(fam) == N and check(fam, N, K), (N, K)
        count += 1
print(f"Prop 3.3 constructions: all {count} admissible (N,K) for 2<=K<=7 verified")

# kappa formula vs least admissible K
for N in range(3, 200):
    least = min(K for K in range(1, 40) if admissible(N, K))
    kap = int(np.ceil(np.sqrt(N + 1) - 1e-12))
    s = int(round(np.sqrt(N + 2)))
    if s*s == N + 2 and s % 2 == 1: kap += 1
    assert least == kap, (N, least, kap)
print("kappa formula agrees with Prop 3.3 for 3<=N<200")

# Lemma 3.2: half-liberated constructions
def Bz(z):
    return [np.array([[0, zi], [np.conj(zi), 0]]) for zi in z]
for N in [4, 6, 8]:
    blocks = []
    for j in range(N//2):
        z = np.zeros(N, complex); z[2*j] = 1/np.sqrt(2); z[2*j+1] = 1j/np.sqrt(2)
        blocks.append(Bz(z))
    A = [np.block([[blocks[b][i] if b == c else np.zeros((2, 2)) for c in range(N//2)] for b in range(N//2)]) for i in range(N)]
    C = np.array([[tr(A[i] @ A[j]) for j in range(N)] for i in range(N)])
    assert np.allclose(C, np.eye(N)/N) and all(abs(tr(a)) < 1e-12 for a in A)
    assert np.allclose(sum(a @ a for a in A), np.eye(N))
    # half-commutation abc = cba
    for a, b, c in itertools.product(range(N), repeat=3):
        assert np.allclose(A[a] @ A[b] @ A[c], A[c] @ A[b] @ A[a])
print("Lemma 3.2: even N block point of size N balanced on V_2 (N=4,6,8)")
rng = np.random.default_rng(1)
for N in [3, 4, 5]:
    X = rng.normal(size=(N, N)) + 1j*rng.normal(size=(N, N)); U, _ = np.linalg.qr(X)
    D = sum(np.real(np.outer(U[:, k], U[:, k].conj())) for k in range(N))
    assert np.allclose(D, np.eye(N))
print("Lemma 3.2: sum of D(z) over the columns of a unitary is 1_N (stationary size 2N)")

# Theorem 3.4: even K construction balanced on V_3
for m in [1, 2, 3]:
    K = 2*m; W = weyl(m); mats = []
    for key in W:
        for ph in [1, 1j]:
            X = ph*W[key]
            mats.append(np.block([[np.zeros((m, m)), X], [X.conj().T, np.zeros((m, m))]]))
    N = len(mats); A = [M/np.sqrt(N) for M in mats]
    assert all(abs(np.trace(a)) < 1e-10 and np.allclose(a, a.conj().T) for a in A)
    assert np.allclose(sum(a @ a for a in A), np.eye(K))
    C = np.array([[tr(A[i] @ A[j]) for j in range(N)] for i in range(N)])
    assert np.allclose(C, np.eye(N)/N)
    for i, j, k in itertools.product(range(N), repeat=3):
        assert abs(tr(A[i] @ A[j] @ A[k])) < 1e-12
    print(f"Thm 3.4: K={K}, N={N}=K^2/2 point balanced on V_3 verified")
