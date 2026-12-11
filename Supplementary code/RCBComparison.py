import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB


def RCB(X, r, display = False, seed = None, time_limit = None):
    Z     = X.copy()
    m, n  = X.shape
    for i in range(m):
        for j in range(n):
            if   X[i,j] > 0 : Z[i,j] =  1.0
            elif X[i,j] < 0 : Z[i,j] = -1.0
            else:             Z[i,j] =  0.0
    
    udisj = np.any(Z < 0)

    start_time = time.time()
    model      = gp.Model()

    if not display: model.Params.OutputFlag = 0
    model.Params.NonConvex  = 2
    if seed is not None:       model.Params.Seed      = seed
    if time_limit is not None: model.Params.TimeLimit = time_limit
    #model.Params.MIPFocus   = 1
    #model.Params.Heuristics = 0.5
    U = model.addMVar((m, r), vtype=GRB.BINARY)
    V = model.addMVar((r, n), vtype=GRB.BINARY)
    
    if udisj:
        P = (Z  > 0).astype(int)  # Positive entries (must be covered)
        A = (Z != 0).astype(int)  # Allowed entries (can be covered)
        model.addConstr(U @ V >= P)
        model.addConstr(U @ V <= r * A)
        
    else:
        model.addConstr(U @ V >= Z)
        model.addConstr(U @ V <= r * Z)

    
    model.optimize()
    end_time = time.time()
    runtime  = end_time - start_time

    if model.status==2:
        print(f"RCB - Rectangle covering of size {r} - time: {runtime:.2f} seconds")
        return U.X, V.X, r, runtime
    if model.status==3:
        print(f"RCB - No rectangle covering of size {r} - time: {runtime:.2f} seconds")
        return [], [], None, end_time - start_time

    print(f"RCB - Optimization ended with status {model.status} -  r={r} - time: {runtime:.2f} seconds")
    raise RuntimeError("RCB: no feasibility or infeasibility conclusion (status " + str(model.Status) + ")")


def RCB_MILP(X, r, display = False, seed = None, time_limit = None):
    Z     = X.copy()
    m, n  = X.shape
    for i in range(m):
        for j in range(n):
            if   X[i,j] > 0 : Z[i,j] =  1.0
            elif X[i,j] < 0 : Z[i,j] = -1.0
            else:             Z[i,j] =  0.0

    udisj = np.any(Z < 0)

    start_time = time.time()
    model      = gp.Model()

    if not display: model.Params.OutputFlag = 0
    if seed is not None:       model.Params.Seed      = seed
    if time_limit is not None: model.Params.TimeLimit = time_limit
    #model.Params.MIPFocus   = 1
    #model.Params.Heuristics = 0.5

    U = model.addMVar((m, r), vtype=GRB.BINARY)
    V = model.addMVar((r, n), vtype=GRB.BINARY)

    # Explicit linearization of Y[i,k,j] = U[i,k] * V[k,j]
    Y = model.addMVar((m, r, n), lb=0.0, ub=1.0,
                      vtype=GRB.CONTINUOUS)

    model.addConstr(Y <= U.reshape((m, r, 1)))
    model.addConstr(Y <= V.reshape((1, r, n)))
    model.addConstr(Y >= U.reshape((m, r, 1))
                       + V.reshape((1, r, n)) - 1)

    UV = Y.sum(axis=1)

    if udisj:
        P = (Z  > 0).astype(int)
        A = (Z != 0).astype(int)
        model.addConstr(UV >= P)
        model.addConstr(UV <= r * A)

    else:
        model.addConstr(UV >= Z)
        model.addConstr(UV <= r * Z)

    model.optimize()
    end_time = time.time()
    runtime  = end_time - start_time

    if model.status==2:
        print(f"RCB MILP - Rectangle covering of size {r} - time: {runtime:.2f} seconds")
        return U.X, V.X, r, runtime

    if model.status==3:
        print(f"RCB MILP - No rectangle covering of size {r} - time: {runtime:.2f} seconds")
        return [], [], None, end_time - start_time

    print(f"RCB MILP - Optimization ended with status {model.status} - r={r} - time: {runtime:.2f} seconds")
    raise RuntimeError("RCB MILP: no feasibility or infeasibility conclusion (status " + str(model.Status) + ")")
