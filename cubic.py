"""Question 3.8 and the surrounding examples (odd K): for which N does the free real sphere admit a
point of size K balanced on V_3?  Analytic gradients, L-BFGS from random starts.
The final 300 starts are for (K,N)=(5,9) only. A positive residual is not a proof of nonexistence.
Unknowns: N traceless Hermitian KxK matrices A_i.  Residual:
sum (tr A_aA_b - delta/N)^2 + ||sum A_a^2 - 1||^2 + sum |tr A_aA_bA_c|^2  (tr normalized)."""
# Keep each standalone check on a single BLAS thread.
import os
if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run these checks without Python's -O option.")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.optimize import minimize

def unpack(x, N, K):
    M = x[:N*K*K].reshape(N, K, K) + 1j*x[N*K*K:].reshape(N, K, K)
    A = (M + M.conj().transpose(0, 2, 1))/2
    return A - np.einsum('nii->n', A)[:, None, None]/K*np.eye(K)

def fg(x, N, K):
    A = unpack(x, N, K); I = np.eye(K)
    g = np.einsum('aij,bji->ab', A, A).real/K - np.eye(N)/N
    S = np.einsum('aij,ajk->ik', A, A) - I
    AA = np.einsum('bij,cjk->bcik', A, A)
    t = np.einsum('aij,bcji->abc', A, AA)/K
    f = np.sum(g**2) + np.sum(np.abs(S)**2) + np.sum(np.abs(t)**2)
    G = (4/K)*np.einsum('ab,bij->aij', g, A)
    G += 2*(np.einsum('aij,jk->aik', A, S) + np.einsum('ij,ajk->aik', S, A))
    Mm = np.einsum('abc,bcij->aij', t.conj(), AA)
    G += (3/K)*(Mm + Mm.conj().transpose(0, 2, 1))
    G = G - np.einsum('nii->n', G)[:, None, None]/K*I
    GT = G.transpose(0, 2, 1)
    grad = np.concatenate([GT.real.ravel(), -GT.imag.ravel()])
    return f, grad

def search(N, K, starts, seed=0):
    rng = np.random.default_rng(seed); best = np.inf
    for _ in range(starts):
        x0 = rng.normal(size=2*N*K*K)/np.sqrt(N*K)
        r = minimize(fg, x0, args=(N, K), jac=True, method="L-BFGS-B",
                     options={"maxiter": 200000, "maxcor": 50, "ftol": 1e-30, "gtol": 1e-16})
        best = min(best, r.fun)
        if best < 1e-24: break
    return best

if __name__ == "__main__":
    # gradient check
    N, K = 3, 3; x = np.random.default_rng(1).normal(size=2*N*K*K)
    f0, g0 = fg(x, N, K); h = 1e-6; e = np.zeros_like(x); num = []
    for k in range(10):
        e[:] = 0; e[k] = h; num.append((fg(x + e, N, K)[0] - fg(x - e, N, K)[0])/(2*h))
    assert np.allclose(num, g0[:10], rtol=1e-5, atol=1e-7)
    for K, Ns, st in [(3, [2, 3, 4], 200), (5, range(2, 13), 60)]:
        for N in Ns:
            print(f"K={K} N={N}: min residual {search(N, K, st):.2e}", flush=True)
    for N in [9]:
        print(f"K=5 N={N}, 300 more starts: min residual {search(N, 5, 300, seed=7):.2e}", flush=True)
