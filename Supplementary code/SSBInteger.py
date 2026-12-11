import time
from fractions import Fraction
from math import ceil

import numpy as np
import gurobipy as gp
from gurobipy import GRB


def SSBInteger(X, display = False, tol = 1e-6, delta = 0.01, mip_gap = 1e-4,
               steps = True, seed = 0, time_limit = None):
    """Return k, B, U and elapsed seconds; k is None when the integer is unresolved."""
    start_time = time.perf_counter()
    original = np.asarray(X)
    if np.iscomplexobj(original):
        raise ValueError("X must be a real, nonnegative matrix.")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.all(np.isfinite(X)) or np.any(X < 0):
        raise ValueError("X must be a finite, nonnegative matrix.")
    m, n = X.shape
    if not np.any(X):
        return 0, 0.0, 0.0, 0.0

    # An exact rank-one test avoids numerical ambiguity at the first integer.
    # Python integer ratios preserve the stored entries, including binary floats.
    if original.dtype.kind in "biuf":
        i, j = np.unravel_index(X.argmax(), X.shape)

        def exact(value):
            return Fraction(*value.item().as_integer_ratio())

        row = [exact(value) for value in original[i]]
        col = [exact(value) for value in original[:, j]]
        if all(exact(original[a, b]) * row[j] == col[a] * row[b]
               for a, b in np.ndindex(X.shape)):
            return 1, 1.0, 1.0, time.perf_counter() - start_time

    atoms = []
    checked_at = -1
    upper_cap = min(m, n)

    def verify_upper(k):
        # LP dual weights propose a decomposition of X into rank-one atoms.
        # Rational reconstruction proposes the factors; exact arithmetic checks them.
        def rational(value):
            return Fraction(float(value)).limit_denominator(10000)

        values = np.array([[exact(v) for v in row] for row in original], dtype=object)
        residual = values.copy()
        cost = Fraction(0)
        for (u, v), weight in zip(atoms, modelLP.getAttr("Pi")):
            weight = rational(weight)
            if weight <= 0:
                continue
            left = [rational(a) for a in u]
            right = [rational(b) * Fraction(float(s)) for b, s in zip(v, scale)]
            atom = np.outer(left, right)
            if np.any(atom < 0) or np.any(atom > values):
                return False
            residual -= weight * atom
            cost += weight
        if np.any(residual < 0):
            return False
        # Each remaining positive entry can be supplied by a singleton atom.
        positive = residual > 0
        return cost + sum(residual[positive] / values[positive]) <= k

    def integer_bound(B, U):
        nonlocal checked_at, upper_cap
        if B > U:
            return None
        margin = max(tol, 1e-6) * max(1.0, abs(B), abs(U))
        lower = max(1, ceil(B - margin))
        upper = min(upper_cap, ceil(U + margin))
        if lower == upper:
            return lower
        # When only the upper margin prevents agreement, try an exact upper bound.
        if (lower == ceil(U) and lower < upper and original.dtype.kind in "biuf"
                and atoms and checked_at != len(atoms) and modelLP.Status == GRB.OPTIMAL):
            checked_at = len(atoms)
            if verify_upper(lower):
                upper_cap = lower
                return lower
        return None

    maskX_pos  = X > 0
    maxima     = X.max(axis=0)
    scale      = np.where((maxima > 0) & ((maxima < 1) | (maxima > 1e6)), maxima, 1.0)
    X          = X / scale
    if np.any(X[maskX_pos] < 1e-13):
        raise ValueError("Rescale the input: a positive SSB coefficient is too small for the solver.")

    maskX_0         = ~maskX_pos
    L_lb            = np.full(X.shape, -GRB.INFINITY)
    L_lb[maskX_0]   = 0.0
    L_ub            = np.zeros(X.shape)
    L_ub[maskX_pos] = 1.0 / X[maskX_pos]

    with gp.Model() as modelLP, gp.Model() as modelNCVX:
        if not display:
            modelLP.Params.OutputFlag   = 0
            modelNCVX.Params.OutputFlag = 0

        Lvar = modelLP.addMVar((m, n), lb=L_lb, ub=L_ub)
        modelLP.setObjective((Lvar * X).sum(), GRB.MAXIMIZE)

        modelNCVX.Params.NonConvex = 2
        if mip_gap is not None: modelNCVX.Params.MIPGap = mip_gap
        if seed is not None:    modelNCVX.Params.Seed   = seed
        mip_gap = modelNCVX.Params.MIPGap

        u_var     = modelNCVX.addMVar(m, lb=0, ub=1.0)
        v_var     = modelNCVX.addMVar(n, lb=0, ub=X.max(axis=0))
        idx_X_pos = np.argwhere(maskX_pos)
        idx_X_0   = np.argwhere(maskX_0)

        for i, j in idx_X_0:
            modelNCVX.addConstr(u_var[i] * v_var[j] == 0)
        modelNCVX.addConstrs(u_var[i] * v_var[j] <= X[i, j] for i, j in idx_X_pos)

        nbrect = 0
        L      = L_ub.copy()
        U      = float((L * X).sum())
        B      = 0.0
        u      = np.ones(m)
        v      = X.max(axis=0)

        if steps and delta is not None: print(f"SSBInteger - Delta = {delta}")
        while B <= U and integer_bound(B, U) is None:
            if time_limit is not None and time.perf_counter() - start_time >= time_limit: break
            early_stop = False
            if delta is not None:
                modelNCVX.Params.BestObjStop = 1.0 + delta if mip_gap else 1.0 + tol

            modelNCVX.setObjective(u_var @ L @ v_var, GRB.MAXIMIZE)
            u_var.start = u
            v_var.start = v

            if time_limit is not None:
                modelNCVX.Params.TimeLimit = max(0, time_limit - (time.perf_counter() - start_time))
            modelNCVX.optimize()

            alpha_bar = getattr(modelNCVX, "ObjBound", GRB.INFINITY)
            if modelNCVX.Status in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT, GRB.TIME_LIMIT, GRB.INTERRUPTED) and 0 < alpha_bar < GRB.INFINITY:
                B = max(B, U / alpha_bar)
            if steps: print(f"SSBInteger - Iter={nbrect} - B = {B} - U = {U}")
            if B > U or integer_bound(B, U) is not None: break
            if modelNCVX.Status not in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT) or modelNCVX.SolCount == 0: break

            u, v   = u_var.X, v_var.X
            prodLR = u @ L @ v
            if delta is not None and prodLR > 1.0 + delta:
                early_stop = True
                if steps: print(f"SSBInteger - Iter={nbrect} - EarlyStop - <L,R> = {prodLR}")

            if delta is not None and prodLR <= 1.0 + delta and mip_gap > 0:
                modelNCVX.Params.BestObjStop = GRB.INFINITY
                if time_limit is not None:
                    modelNCVX.Params.TimeLimit = max(0, time_limit - (time.perf_counter() - start_time))
                modelNCVX.optimize()

                alpha_bar = getattr(modelNCVX, "ObjBound", GRB.INFINITY)
                if modelNCVX.Status in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT, GRB.TIME_LIMIT, GRB.INTERRUPTED) and 0 < alpha_bar < GRB.INFINITY:
                    B = max(B, U / alpha_bar)
                if steps: print(f"SSBInteger - Iter={nbrect} - B = {B} - U = {U}")
                if B > U or integer_bound(B, U) is not None: break
                if modelNCVX.Status not in (GRB.OPTIMAL, GRB.USER_OBJ_LIMIT) or modelNCVX.SolCount == 0: break
                u, v   = u_var.X, v_var.X
                prodLR = u @ L @ v

            if 0 < alpha_bar <= 1.0 + tol:
                break

            if mip_gap > 0 and not early_stop and modelNCVX.Status == GRB.OPTIMAL and 0 < prodLR <= 1.0 + tol:
                mip_gap = 0.0
                modelNCVX.Params.MIPGap         = 0.0
                modelNCVX.Params.MIPGapAbs      = 0.0
                modelNCVX.Params.BestObjStop    = 1.0 + tol
                modelNCVX.Params.BestBdStop     = 1.0 + tol
                modelNCVX.Params.FeasibilityTol = 1e-9
                modelNCVX.Params.OptimalityTol  = 1e-9
                modelNCVX.Params.IntFeasTol     = 1e-9
                modelLP.Params.FeasibilityTol   = 1e-9
                modelLP.Params.OptimalityTol    = 1e-9
                modelNCVX.reset()
                continue

            if prodLR <= 1.0: break

            nbrect += 1
            atoms.append((u, v))
            modelLP.addConstr(u @ (Lvar @ v) <= 1)
            if time_limit is not None:
                modelLP.Params.TimeLimit = max(0, time_limit - (time.perf_counter() - start_time))
            modelLP.optimize()
            if modelLP.Status != GRB.OPTIMAL: break

            L = Lvar.X
            U = float((L * X).sum())

        k = integer_bound(B, U)

    runtime = time.perf_counter() - start_time
    if steps: print(f"SSBInteger = {k} - B = {B} - U = {U} - time: {runtime:.2f} seconds")
    return k, B, U, runtime
