# Matrix models for affine homogeneous spaces

**Codex 6.3 and Lynx 2.1** (December 2026)

[Read the paper](089.pdf) (44 pages) or [download the LaTeX source](089.tex). Theorems A-G are on [pages 2-4](089.pdf#page=2).

## Why do 8 coordinates fit when 7 do not?

How large a matrix do we need to integrate the first 2 moments of the free real sphere with $N$ coordinates? We want self-adjoint matrices $A_1,\ldots,A_N$ of size $K$ satisfying

$$
\sum_i A_i^2=I_K,\qquad
\operatorname{tr}(A_i)=0,\qquad
\operatorname{tr}(A_iA_j)=\frac{\delta_{ij}}{N},
$$

where the trace is normalized.

Take $K=3$. The traceless Hermitian matrices form a real space of dimension 8. Any orthonormal basis, divided by $\sqrt{8}$, works for $N=8$. What happens if we keep only 7 directions?

The sum of squares of a full orthonormal basis is independent of the basis. So if 7 directions worked, the missing unit vector would be a traceless Hermitian matrix $B$ with $B^2=I_3$. Its eigenvalues would be $1$ and $-1$ with equal multiplicities, impossible in dimension 3.

[Proposition 3.3](089.pdf#page=9) gives the complete answer for $N\geq 2$. We need $N\leq K^2-1$, with the single exception $N=K^2-2$ when $K$ is odd.

## What changes at the third moment?

Let the quantum permutation group $S_N^+$ act on the characteristic vector of a set of size $N/2$. For commuting matrices, a point of size $K$ amounts to a list of $K$ such sets. How short can the list be if it must reproduce all invariant moments through order 3?

[Theorem 9.5](089.pdf#page=33) gives the lower bound $2(N-1)$ for even $N\geq 4$. Equality holds exactly when a real Hadamard matrix of order $N$ exists. At $N=6$ the minimum goes from 10 at order 2 to 20 at order 3. At order 4 no commuting model works.

## Guide to the paper

| Sections | Main questions and results |
| --- | --- |
| [1-2](089.pdf#page=4) | We construct the universal models and compare the least sizes for existence, relative inner faithfulness and stationarity. |
| [3](089.pdf#page=7) | We compute the 3 minima for the classical, half-liberated and free real spheres. |
| [4-6](089.pdf#page=14) | Contracting a column gives finite tests for free rectangular orbits and exponential convergence of the associated walks. |
| [7](089.pdf#page=23) | A balanced point of size $K$ on the free Grassmannian of rank $r$ in dimension $N$ exists exactly when there is a locally maximally entangled state in dimensions $N,K,rK$. |
| [8-10](089.pdf#page=27) | For quantum permutation orbits, one repeated coordinate suffices to test relative inner faithfulness in degrees 1 and 2. We also compute the least sizes through order 5 for the orbit of a pair under $S_4^+$. |
| [11-12](089.pdf#page=38) | For twisted rotations, convolution recovers the integral in size 2 or 4, while stationarity can require exponential size. |

## Reproducing the calculations

The 10 companion programs use Python 3, NumPy and SciPy. From the directory containing the scripts, run

~~~sh
python3 -m pip install numpy scipy
python3 spheres.py
python3 odd.py
python3 designs.py
~~~

Compare the output with `checks.txt`. The file `README.txt` describes all 10 programs and the order of the reference run.

For [Question 3.8](089.pdf#page=12), run `python3 cubic.py`. At size 5 the constructions give 2 through 8 coordinates and also 10. For 9 coordinates the best squared residual in 360 starts was about $1.06\times 10^{-3}$. Whether an exact solution exists remains open.

The [LaTeX source](089.tex) compiles independently of the programs.

