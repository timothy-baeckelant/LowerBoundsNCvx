# Supplementary code

These three modules accompany the rectangle covering bound (RCB) and self-scaled bound (SSB) experiments. Run the Python examples from the repository root, the directory containing `LowerBounds.py` and `SlackMat.mat`.

| Module | Result |
| --- | --- |
| `RCBComparison.py` | Tests whether a rectangle cover of a given size exists, using either the bilinear model or its direct MILP linearization. |
| `SSBRelaxation.py` | Computes a numerical estimate of the Fawzi–Parrilo SDP relaxation of the SSB. |
| `SSBInteger.py` | Computes the integer lower bound on nonnegative rank induced by the SSB when the numerical bounds determine its value. |

The examples were tested with Python 3.11, Gurobi 11.0.0 and SCS 3.2.7. Gurobi requires a valid license. To install the Python packages used by the examples, run the following command from the repository root.

```sh
python -m pip install -r requirements.txt "numpy==1.24.3" "scipy==1.10.1" "gurobipy==11.0.0"
```

## Rectangle covering: bilinear and direct MILP models

Both functions return `U, V, r, runtime` for a feasible cover and `[], [], None, runtime` for proven infeasibility. Times are in seconds. A negative matrix entry is unspecified and may be covered.

For each matrix $X$, the paper tests both formulations at $r=\mathrm{RCB}(X)$ and at $r=\mathrm{RCB}(X)-1$, using the same seeds 0 through 29. Here $\mathrm{RCB}(M_5)=4$. To use the dodecahedron, import `Sdodecahedron` from `LowerBounds` and set `X, rcb = Sdodecahedron, 9`.

```python
import sys
from statistics import mean
from gurobipy import GRB
from LowerBounds import ledm

sys.path.insert(0, "Supplementary code")
from RCBComparison import RCB, RCB_MILP

X, rcb = ledm(5), 4
for r in (rcb, rcb - 1):
    for method in (RCB, RCB_MILP):
        times = []
        for seed in range(30):
            try:
                _, _, _, runtime = method(X, r, seed=seed, time_limit=3600)
            except RuntimeError as err:
                if not str(err).endswith(f"(status {GRB.TIME_LIMIT})"):
                    raise
                continue
            times.append(runtime)
        average = f"{mean(times):.3f} s" if times else ">1h"
        print(f"{method.__name__}, r={r}: {average}")
```

On `ledm(5)`, both models find a cover at size 4 and prove infeasibility at size 3. Each reported mean uses the runs that reached a decision within the one-hour limit.

## SDP relaxation of the SSB

`SSBRelaxation` implements equation (18) of Fawzi and Parrilo for a nonnegative matrix. It returns the numerical dual objective and elapsed time, including model construction and solution. The example uses one BLAS thread and reports the median of three timings, as in the paper. Run this block in a fresh Python process so the thread settings take effect before NumPy and SCS load. [Fawzi and Parrilo](https://arxiv.org/abs/1404.3240)

```python
import os
import sys
from statistics import median

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

from LowerBounds import ledm
sys.path.insert(0, "Supplementary code")
from SSBRelaxation import SSBRelaxation

X = ledm(5)
runs = [SSBRelaxation(X) for _ in range(3)]
print(f"SDP = {median(value for value, _ in runs):.6f}")
print(f"Median time = {median(seconds for _, seconds in runs):.3f} s")
```

The expected value on `ledm(5)` is approximately 3.594235. Near an integer, the last digits can reflect solver tolerances; applying a ceiling directly to the returned objective can overstate the rank bound. SCS uses absolute and relative tolerances of `1e-7` by default. Rows or columns with a positive maximum below 1 or above `1e6` are rescaled before the squared coefficients are formed.

## Integer bound induced by the SSB

```python
import sys
from LowerBounds import ledm

sys.path.insert(0, "Supplementary code")
from SSBInteger import SSBInteger

k, B, U, seconds = SSBInteger(ledm(5), delta=0.01, seed=0, steps=False)
print(k, B, U, seconds)
```

On `ledm(5)`, the expected value of `k` is 5. Set `delta=None` to disable early termination within the separation solves. The outer computation can still stop when the integer is determined. Set `steps=True` to display the iterates.

The stopping criterion in the paper is $\lceil B\rceil=\lceil U\rceil$. Here `B` and `U` are the numerical lower and upper estimates of the SSB. The implementation uses a margin when a value lies near an integer. When the upper estimate lies at an integer, the LP weights can supply a decomposition of $X$ into admissible rank-one matrices. The code checks this decomposition and its total weight in exact rational arithmetic before using it as an upper bound. On `correl(3)`, this gives `k=7` with either `delta=0.01` or `delta=None` (seed 0).

If the bounds leave the integer unresolved, the function returns `k=None` together with `B` and `U`. The zero matrix returns 0. For ordinary integer and floating-point arrays, nonzero rank-one matrices are recognized by exact cross products of the stored entries and return 1.
