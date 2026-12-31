"""Run every analytic and numerical control, then compare or save CSV tables.

Default mode only reads data/. Use --output DIRECTORY to write a new set.
"""
import argparse
import csv
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

import benchmark
import bulk
import evolve
import extremal
import flow
import geometry
import jets
import lattice
import modular
import rates
import scalar


DATA = Path(__file__).resolve().parent / "data"


def calculate():
    worst = geometry.self_test()
    J = modular.self_test()
    coeff = jets.verify()
    maxerr = scalar.self_test()
    print(f"100 chart tests: max coordinate error {worst:.3g}")
    print(f"Choi state: J = {J:.12g}, both signs and 1024 Pauli strings checked")
    print(f"Tilt at exp(chi) = 2: {coeff} for a = 1, b = 2")
    print(f"Vacuum and static black hole: max absolute error {maxerr:.3g}")
    print("Rates (gap, pair, flat, real gap, real flat):",
          " ".join(f"{x:.10g}" for x in rates.exponents()))

    yield "rates", ("n pair_log flat_log real_log pair_bound flat_bound real_bound",
                    rates.verify())
    yield "benchmark", ("scale eta base A B tau ideal_gap allowance conditional_rate "
                        "optimal_tau conditional_best", benchmark.scan())
    yield "sectors", ("fraction P Q j defect", geometry.sector_test())
    yield "lattice", ("h P Q j j_cft aligned counter counter_cft floor_change grid_change",
                      lattice.convergence())
    curves = flow.scan()
    yield "flow", ("h boosted time shift theory error shift_high theory_high error_high "
                   "shift_low theory_low error_low", curves)
    # Compact columns for the figure. Use the same samples as the long table.
    selected = {(r[1], r[2]): r for r in curves if r[0] == 64}
    times = sorted({t for _, t in selected})
    plot = [[t, *selected[0, t][3:5], *selected[1, t][3:5]] for t in times]
    yield "profiles", ("time vacuum vacuum_cft boost boost_cft", plot)
    yield "grid", ("h steps tau low_max high_min allowance gap rate", flow.grid_checks())
    yield "bulk", ("ell turn width target length width_error length_error control "
                   "radial mass density", bulk.test_inverse())
    yield "scalar", ("Delta h defect prediction ratio slope control", scalar.scan())
    yield "evolution", ("steps T norm0 norm1 normalized length_coefficient "
                        "initial_error momentum_error", evolve.scan())
    tilted, later = extremal.scan()
    yield "tilt", ("steps nodes ell opposite connected difference ratio "
                   "untilted_error constraint_error iterations residual", tilted)
    yield "later", ("steps nodes T ell straight bent difference ratio "
                    "iterations residual", later)


def format_value(value):
    if value is None:
        return ""
    return format(value, ".16g")


def save(folder, name, columns, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/(name+".csv")).open("w", newline="", encoding="ascii") as fp:
        table = csv.writer(fp, lineterminator="\n")
        table.writerow(columns)
        table.writerows([[format_value(x) for x in row] for row in rows])


def compare(name, columns, rows):
    with (DATA/(name+".csv")).open(newline="", encoding="ascii") as fp:
        reader = csv.reader(fp)
        if next(reader) != columns:
            raise AssertionError(f"{name} header changed")
        reference = list(reader)
    if len(reference) != len(rows):
        raise AssertionError(f"{name} row count changed")
    # Absolute tolerances cover alternative BLAS/LAPACK implementations.
    # The near-zero scalar residual is also checked as a ratio in scalar.scan.
    for index, column in enumerate(columns):
        if name in ("tilt", "later") and column == "iterations":
            # Iteration counts depend on rounding. The solver and residual
            # checks enforce convergence separately.
            if max(row[index] for row in rows) > 40:
                raise AssertionError("arc iteration limit exceeded")
            continue
        ref = np.array([float(row[index]) if row[index] else np.nan for row in reference])
        actual = np.array([row[index] for row in rows], dtype=float)
        atol = 3e-10
        if name in ("flow", "profiles", "lattice", "grid"):
            atol = 2e-8
        if name in ("tilt", "later") and column in ("difference", "residual"):
            atol = 8e-14
        if name == "tilt" and column == "ratio":
            atol = 8e-6
        if name == "later" and column == "ratio":
            atol = .001
        if name == "evolution" and column in ("normalized", "length_coefficient"):
            atol = 2e-7
        if name == "scalar" and column in ("defect", "prediction", "control"):
            atol = 6e-14
        if name == "scalar" and column in ("ratio", "slope"):
            atol = .005
        np.testing.assert_allclose(actual, ref, atol=atol, rtol=1e-9,
                                   err_msg=f"{name}.{column}", equal_nan=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        help="save computed tables instead of comparing to data/")
    args = parser.parse_args()
    for name, (header, rows) in calculate():
        columns = header.split()
        if any(len(row) != len(columns) for row in rows):
            raise AssertionError("invalid table shape")
        if not all(np.isfinite(x) for row in rows for x in row if x is not None):
            raise ArithmeticError("non-finite output")
        if args.output is None:
            compare(name, columns, rows)
        else:
            save(args.output, name, columns, rows)
        print(f"{name:12} {len(rows):3d} rows")
    print("All checks passed." if args.output is None else f"Saved tables in {args.output}")


if __name__ == "__main__":
    main()
