"""Integer checks for the commuting minima in Theorem 9.5 and Proposition 9.6."""
from itertools import combinations
import numpy as np


def halves(n, blocks):
    rows = np.full((len(blocks), n), -1, dtype=int)
    for i, block in enumerate(blocks):
        rows[i, sorted(block)] = 1
    return rows


def check(rows, third):
    k, n = rows.shape
    assert (rows**2 == 1).all()
    assert not rows.sum(axis=1).any() and not rows.sum(axis=0).any()
    assert np.array_equal((n-1) * (rows.T @ rows), k * (n*np.eye(n, dtype=int)-1))
    odd = np.einsum("ai,aj,ak->ijk", rows, rows, rows)
    assert bool(not odd.any()) == third
    if third and k == 2*(n-1):
        dot = rows @ rows.T
        assert np.all(np.sum(dot == -n, axis=1) == 1)
        assert np.all(np.sum(dot == n, axis=1) == 1)
        assert np.all(np.isin(dot, (-n, 0, n)))
        representatives = rows[rows[:, 0] == 1]
        h = np.vstack((np.ones(n, dtype=int), representatives))
        assert np.array_equal(h @ h.T, n*np.eye(n))
    print(f"N={n}, K={k}: first and second moments exact, third moments match: {third}")


def shift(s, t, p):
    return {(a+t) % p for a in s}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that all checks are enabled.")
    # Complementary pairs of sign rows of Sylvester matrices.
    h = np.array([[1]])
    for power in range(1, 6):
        h = np.block([[h, h], [h, -h]])
        if power >= 2:
            check(np.vstack((h[1:], -h[1:])), True)

    # Normalized Paley matrix, q=11.
    squares = {j*j % 11 for j in range(1, 11)}
    c = np.array([[int(a != b) * (1 if (a-b) % 11 in squares else -1)
                   for b in range(11)] for a in range(11)])
    paley = np.ones((12, 12), dtype=int)
    paley[1:, 1:] = c - np.eye(11, dtype=int)
    check(np.vstack((paley[1:], -paley[1:])), True)

    s = set(range(5))
    six = [{5, j, (j+1) % 5} for j in s] + [s-{j, (j+2) % 5} for j in s]
    check(halves(6, six), False)
    check(halves(6, list(combinations(range(6), 3))), True)

    a, b = {0, 1, 2, 3, 8}, {0, 1, 4, 6, 8}
    assert [len(a & shift(a, j, 11)) for j in range(1, 6)] == [3,2,2,1,2]
    assert [len(b & shift(b, j, 11)) for j in range(1, 6)] == [1,2,2,3,2]
    blocks = [shift(a, j, 11) | {11} for j in range(11)]
    blocks += [set(range(11))-shift(b, j, 11) for j in range(11)]
    v = halves(12, blocks)
    check(v, False)
    for rows in [v[:11], v[11:]]:
        assert np.all(np.sum(rows*np.roll(rows, 1, axis=0), axis=1) != 0)
    # Exact maximum clique in the graph of orthogonal sign rows.
    def max_size(ids):
        if not ids:
            return 0
        i, *others = ids
        return max(max_size(others), 1+max_size([j for j in others if v[i]@v[j] == 0]))
    maximum = max_size(list(range(22)))
    assert maximum <= 10
    print(f"N=12 cyclic example: maximum orthogonal selection = {maximum} of 22 rows")


if __name__ == "__main__":
    main()
