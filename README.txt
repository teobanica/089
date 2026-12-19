Matrix models for affine homogeneous spaces
Computations for version 3

Use Python 3 with NumPy and SciPy. In a virtual environment run

    python3 -m pip install numpy scipy

Run the scripts from this directory. For example, python3 odd.py tests
the cycle constructions. To reproduce the order of checks.txt, use

    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    for name in spheres slices grassmann permutations twisted cubic odd designs qubit pauli
    do
        python3 "$name.py" || exit 1
    done

All scripts are independent. They print their results to standard output.
The reference run in checks.txt used Python 3.12.16, NumPy 2.3.5 and
SciPy 1.17.0. Floating point errors and the numerical optima can vary.
The searches use fixed seeds. The slowest script is cubic.py.

The first six programs were adapted from the checks accompanying
Claude's report on version 2. The size test in grassmann.py and the
ranges in permutations.py have been revised.

    spheres.py       Real spheres, Weyl and spin matrices, even sizes.
    slices.py        Jones-Wenzl projections, slices and half rank.
    grassmann.py     Existence criteria and entangled vectors.
    permutations.py  Repeated coordinates, balanced points, Pauli,
                     Paley and tetrahedral examples.
    twisted.py       Clifford evaluations and plane restrictions.
    cubic.py         Third moments in matrix sizes 3 and 5.

Four additional programs check the results added in version 3.

    odd.py           Section 3. All 108 cases of the cycle construction
                     with odd K from 5 through 15.
    qubit.py         Section 7. Both partial traces for 178 projections
                     of matrix size 2 with N up to 40.
    designs.py       Section 9. Integer checks of the moments, including
                     N = 6 and N = 12. The last test finds the largest
                     orthogonal selection in the cyclic example.
    pauli.py         Section 10. All 364 words through degree 5 for the
                     size 6 point, and a word that fails at degree 6.

The numerical tests illustrate the arguments in the paper. In particular,
a positive residual in cubic.py does not establish a lower bound for
the infimum. The case K = 5, N = 9 remains open in general.
