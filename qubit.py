"""Verify the explicit size-two projections in Theorem 7.8, NumPy only."""
import numpy as np


def projection(n, r):
    # The outer block index is the two-dimensional factor.
    if 2*r > n:
        return np.eye(2*n) - projection(n, n-r)
    delta = n-2*r
    if delta == 0:
        a = np.eye(n) / 2
        b = np.diag(np.exp(2j*np.pi*np.arange(n)/n)) / 2
    else:
        if n % delta:
            raise ValueError("Inadmissible parameters")
        t = n//delta - 1
        j = np.arange(t)
        a = np.kron(np.diag(np.arange(t+1)/(t+1)), np.eye(delta))
        b = np.kron(np.diag(np.sqrt((t-j)*(j+1))/(t+1), -1), np.eye(delta))
    return np.block([[a, b], [b.conj().T, (2*r/n)*np.eye(n)-a]])


def main():
    count = 0
    for n in range(2, 41):
        for r in range(1, n):
            if 2*r != n and n % abs(n-2*r):
                continue
            p = projection(n, r)
            def same(a, b):
                np.testing.assert_allclose(a, b, atol=1e-12, rtol=0)
            same(p @ p, p)
            same(p.conj().T, p)
            blocks = p.reshape(2, n, 2, n)
            same(np.einsum("aibi->ab", blocks), r*np.eye(2))
            same(np.einsum("aiaj->ij", blocks), (2*r/n)*np.eye(n))
            count += 1
    print(f"Size two, N=2..40: {count} projections and both partial traces verified.")


if __name__ == "__main__":
    main()
