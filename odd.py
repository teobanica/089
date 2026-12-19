"""Cubic balance in odd matrix size. Run with Python 3 and NumPy."""
import numpy as np


def edge_rows(k, n):
    """Column a gives the entries (B_a)_{j,j+1} on the oriented cycle."""
    j = np.arange(k)
    if n % 2 == 0:
        # Hermitian pairs from n/2 Weyl matrices on the first diagonal.
        z = np.exp(2j * np.pi * np.outer(j, np.arange(n // 2)) / k)
        return np.column_stack((z, 1j * z)) / np.sqrt(2)
    if n > k:
        # Orthogonal complement in the real 2k-dimensional edge space.
        z = edge_rows(k, 2 * k - n)
        q, _ = np.linalg.qr(np.vstack((z.real, z.imag)), mode="complete")
        return np.sqrt(k / 2) * (q[:k, -n:] + 1j * q[k:, -n:])

    theta = np.pi - np.pi / k
    c = -1 / (2 * np.cos(theta))
    x, y = np.sqrt((1 + c) / 2), 1j * np.sqrt((1 - c) / 2)
    co, si = np.cos(theta * j), np.sin(theta * j)
    # Rotate (x,y) by j theta, fix 1/sqrt(2), then append rotating planes.
    t = (n - 1) // 2
    z = np.exp(-2j * np.pi * np.outer(j, np.arange(1, t)) / k)
    return np.column_stack((co*x - si*y, si*x + co*y, np.ones(k)/np.sqrt(2),
                            z/np.sqrt(2), 1j*z/np.sqrt(2)))


def check(b):
    n, k, _ = b.shape
    close = np.testing.assert_allclose
    close(b, b.conj().transpose(0, 2, 1), atol=1e-11, rtol=0)
    close(np.trace(b, axis1=1, axis2=2), 0, atol=1e-11)
    close(np.einsum("aij,bji->ab", b, b) / k, np.eye(n), atol=1e-11, rtol=0)
    close((b @ b).sum(axis=0), n * np.eye(k), atol=1e-11, rtol=0)
    products = b[:, None] @ b[None, :]
    close(np.einsum("abij,cji->abc", products, b) / k, 0, atol=1e-11)


def main():
    for k in range(5, 16, 2):
        j = np.arange(k)
        sizes = [*range(2, 2*k-1), 2*k]
        for n in sizes:
            z = edge_rows(k, n)
            b = np.zeros((n, k, k), complex)
            b[:, j, (j+1) % k] = z.T
            b[:, (j+1) % k, j] = z.T.conj()
            check(b)
        print(f"C_{k}: all {len(sizes)} sizes N=2,...,{2*k-2} and {2*k} passed")


if __name__ == "__main__":
    main()
