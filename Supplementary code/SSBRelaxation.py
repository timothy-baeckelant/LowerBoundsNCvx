"""Fawzi and Parrilo's SDP relaxation of the self-scaled bound, Eq. (18).
Reference: https://arxiv.org/abs/1404.3240

To reproduce the single-thread timings, set OPENBLAS_NUM_THREADS,
MKL_NUM_THREADS, BLIS_NUM_THREADS and OMP_NUM_THREADS to 1 before starting Python.

From the repository root:
    import sys
    sys.path.insert(0, "Supplementary code")
    from LowerBounds import slackngon
    from SSBRelaxation import SSBRelaxation
    value, seconds = SSBRelaxation(slackngon(8))
"""

from itertools import combinations
from time import perf_counter

import numpy as np
import scs
from scipy import sparse


def SSBRelaxation(X, display=False, tol=1e-7, max_iters=100000):
    """Return the numerical dual estimate of tau_+^sos(X) and elapsed seconds.

    The time includes construction and solution. The paper uses SCS 3.2.7
    and one BLAS thread. An inaccurate or interrupted solve raises an error.
    """
    start = perf_counter()
    if np.iscomplexobj(X):
        raise ValueError("X must be real.")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not X.size or not np.isfinite(X).all() or np.any(X < 0):
        raise ValueError("X must be a nonempty finite nonnegative matrix.")

    if not np.any(X):
        return 0.0, perf_counter() - start

    # Positive diagonal row and column scaling preserves this SDP value.
    # Bring very small or large rows/columns to unit maximum before squaring.
    positive = X > 0
    for axis in (1, 0):
        maxima = X.max(axis=axis, keepdims=True)
        rescale = (maxima > 0) & ((maxima < 1) | (maxima > 1e6))
        if np.any(rescale):
            X = X / np.where(rescale, maxima, 1.0)

    # Number the positive entries in column order. Zero entries have index -1.
    m, n = X.shape
    vec = X.ravel(order="F")
    support = positive.ravel(order="F")
    x = vec[support]
    if np.any(x**2 == 0):
        raise ValueError("Some positive entries underflow when squared. Rescale the input.")
    p = len(x)
    index = np.full(m * n, -1, dtype=int)
    index[support] = np.arange(p)
    index = index.reshape((m, n), order="F")

    # The variables are t followed by the lower triangle of symmetric Y.
    col, row = np.triu_indices(p)
    nvars = 1 + len(row)
    Y = np.empty((p, p), dtype=int)
    Y[row, col] = Y[col, row] = np.arange(1, nvars)

    # Rank-one minor identities Y[ij,kl] = Y[il,kj]. A missing term is zero.
    rows, cols, coeffs = [], [], []
    nminors = 0
    for i, k in combinations(range(m), 2):
        for j, l in combinations(range(n), 2):
            a, b = index[i, j], index[k, l]
            c, d = index[i, l], index[k, j]
            left = a >= 0 and b >= 0
            right = c >= 0 and d >= 0
            if left or right:
                if left:
                    rows.append(nminors)
                    cols.append(Y[a, b])
                    coeffs.append(1.0)
                if right:
                    rows.append(nminors)
                    cols.append(Y[c, d])
                    coeffs.append(-1.0)
                nminors += 1
    minors = sparse.coo_matrix((coeffs, (rows, cols)), shape=(nminors, nvars))

    # Y[a,a] <= x[a]^2 for every positive entry.
    diag = Y.diagonal()
    caps = sparse.coo_matrix((np.ones(p), (np.arange(p), diag)), shape=(p, nvars))

    # [[t, x.T], [x, Y]] is PSD. SCS packs its lower triangle by columns
    # and multiplies off-diagonals by sqrt(2). Its cone variable is b - A z.
    block_size = (p + 1) * (p + 2) // 2
    rhs_psd = np.zeros(block_size)
    rhs_psd[1:p + 1] = np.sqrt(2) * x
    psd_rows = np.r_[0, np.arange(p + 1, block_size)]
    weights = np.full(nvars, -np.sqrt(2))
    weights[0] = weights[diag] = -1.0
    psd = sparse.coo_matrix((weights, (psd_rows, np.arange(nvars))),
                            shape=(block_size, nvars))

    objective = np.zeros(nvars)
    objective[0] = 1.0  # minimize t
    data = dict(A=sparse.vstack((minors, caps, psd), format="csc"),
                b=np.r_[np.zeros(nminors), x**2, rhs_psd], c=objective)
    cone = dict(z=nminors, l=p, s=[p + 1])
    solution = scs.solve(data, cone, eps_abs=tol, eps_rel=tol,
                         max_iters=max_iters, verbose=display)
    info = solution["info"]
    if info["status_val"] != 1:
        raise RuntimeError(f"SCS stopped with status '{info['status']}'.")
    return float(info["dobj"]), perf_counter() - start
