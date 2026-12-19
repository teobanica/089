"""Verify every word through degree 5 for the six-dimensional point, Theorem 10.4."""
from itertools import product
from math import sqrt
import numpy as np


sigma = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])


def radial(word):
    # Uniform measure on S^2, via standard Gaussian even moments.
    counts = [word.count(i) for i in range(3)]
    if any(c % 2 for c in counts):
        return 0
    m = 1
    for c in counts:
        for i in range(1, c, 2):
            m *= i
    for j in range(3, len(word)+2, 2):
        m /= j
    return m


def evaluate(word, matrices):
    x = np.eye(2)
    for i in word:
        x = x @ matrices[i]
    return np.trace(x) / 2


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that all checks are enabled.")
    t = (1 + 1/sqrt(5)) / 2
    matrices = []
    for j in range(3):
        v = np.sqrt(np.roll([t, 1-t, 0], j))
        m = v[:, None, None] * sigma
        p = (np.eye(2) + np.einsum("ab,bij->aij", signs, m)) / 2
        np.testing.assert_allclose(p @ p, p, atol=1e-14)
        np.testing.assert_allclose(p.sum(axis=0), 2*np.eye(2), atol=1e-14)
        matrices.append(m)
    worst = 0
    total = 0
    for q in range(6):
        for word in product(range(3), repeat=q):
            exact = radial(word) * evaluate(word, sigma)
            quadrature = np.mean([evaluate(word, m) for m in matrices])
            worst = max(worst, abs(exact - quadrature))
            total += 1
    assert worst < 1e-13
    test = (0, 0, 1, 1, 2, 2)
    assert np.isclose(radial(test), 1/105)
    assert all(evaluate(test, m) == 0 for m in matrices)
    print(f"Pauli point: {total} words through order 5, max discrepancy {worst:.2e}.")
    print("Order 6 witness a^2 b^2 c^2: 0 instead of 1/105.")


if __name__ == "__main__":
    main()
