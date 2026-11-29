"""Verify the R and Python draft-model implementations agree.

Both sides rebuild the modeling frame independently from the same raw
inputs (Torvik CSV, DraftHistory, NBA minutes), so this checks the joins,
the name normalization, the feature engineering, the model fits, and every
published table. Point estimates must agree to TOL. Bootstrap interval
endpoints come from each language's own resamples, so they must agree only
within the stated BOOT_TOL for their scale. Any mismatch exits non-zero.

Run:  python python/03_reconcile.py   (after 02_model.py and R/02_model.R)
"""
from __future__ import annotations

import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"

TOL = 1e-6
# Bootstrap endpoint tolerances, by scale. With 2,000 draws the Monte Carlo
# error of a 2.5% or 97.5% endpoint is about 0.001 on the AUC and log-loss
# scale, so 0.01 is several times that; a curve-band endpoint gets 0.02; the
# coin-flip pick is an integer, so its endpoints may differ by one pick.
BOOT_TOL = {"auc_logloss": 0.01, "curve": 0.02, "pick": 1.0}

FEATURES = ["log_pick", "age", "ht_in", "obpm", "dbpm", "usg", "ts_per",
            "orb_per", "drb_per", "ast_per", "to_per", "blk_per", "stl_per",
            "three_a_pg", "ftr", "class_num"]

# (python table, R table, keys, numeric columns, text columns, tolerance,
#  row filter or None)
TABLES = [
    ("model_frame.csv", "model_frame_r.csv", ["PERSON_ID"],
     ["SEASON", "OVERALL_PICK", "min3", "rotation", *FEATURES],
     ["player_name", "team"], TOL, None),
    ("coefficients_m0.csv", "coefficients_m0_r.csv", ["term"], ["coef"], [],
     TOL, None),
    ("coefficients_m1.csv", "coefficients_m1_r.csv", ["term"], ["coef"], [],
     TOL, None),
    ("metrics.csv", "metrics_r.csv", ["model"],
     ["train_auc", "test_auc", "train_logloss", "test_logloss"], [], TOL, None),
    ("calibration_test.csv", "calibration_test_r.csv", ["quintile"],
     ["n", "mean_pred", "actual"], [], TOL, None),
    ("calibration_test_m0.csv", "calibration_test_m0_r.csv", ["quintile"],
     ["n", "mean_pred", "actual"], [], TOL, None),
    ("pick_curve.csv", "pick_curve_r.csv", ["pick"], ["p_rotation", "coin_flip"],
     [], TOL, None),
    ("test_predictions.csv", "test_predictions_r.csv", ["PERSON_ID"],
     ["SEASON", "OVERALL_PICK", "min3", "rotation", "p_pick_only",
      "p_pick_plus_college", "shift"], ["player_name"], TOL, None),
    ("split_comparison.csv", "split_comparison_r.csv", ["split"],
     ["auc_pick_only", "auc_pick_plus_college", "logloss_pick_only",
      "logloss_pick_plus_college", "auc_gain"], [], TOL, None),
    ("pick_bands.csv", "pick_bands_r.csv", ["band"],
     ["pick_lo", "pick_hi", "n", "made", "observed", "obs_lo", "obs_hi",
      "fitted"], [], TOL, None),
    ("validation.csv", "validation_r.csv", ["check"], ["value", "threshold"],
     ["direction"], TOL, None),
    # Bootstrap outputs: point estimates exact, endpoints within BOOT_TOL.
    ("intervals.csv", "intervals_r.csv", ["stat"], ["estimate", "draws"],
     ["unit"], TOL, None),
    ("intervals.csv", "intervals_r.csv", ["stat"], ["lo", "hi"], [],
     BOOT_TOL["auc_logloss"], pl.col("stat") != "coin_flip_pick"),
    ("intervals.csv", "intervals_r.csv", ["stat"], ["lo", "hi"], [],
     BOOT_TOL["pick"], pl.col("stat") == "coin_flip_pick"),
    ("pick_curve_band.csv", "pick_curve_band_r.csv", ["pick"], ["lo", "hi"],
     [], BOOT_TOL["curve"], None),
]


def compare(py_name: str, r_name: str, keys: list[str], cols: list[str],
            text: list[str], tol: float, row_filter) -> tuple[bool, str, float]:
    py = pl.read_csv(OUT / py_name, null_values=["NA"])
    r = pl.read_csv(OUT / r_name, null_values=["NA"])
    if row_filter is not None:
        py, r = py.filter(row_filter), r.filter(row_filter)
    merged = py.join(r, on=keys, how="full", suffix="_r", coalesce=True)
    if merged.height != py.height or py.height != r.height:
        return False, (f"row counts differ: py={py.height} r={r.height} "
                       f"joined={merged.height}"), float("inf")
    for c in text:
        bad = merged.filter(pl.col(c) != pl.col(f"{c}_r")).height
        if bad:
            return False, f"column {c}: {bad} rows differ", float("inf")
    worst = 0.0
    for c in cols:
        d = (merged[c].cast(pl.Float64) - merged[f"{c}_r"].cast(pl.Float64)
             ).abs().max()
        if d is None:
            return False, f"column {c}: null diff", float("inf")
        worst = max(worst, d)
    return worst <= tol, (f"{py.height} rows, max abs diff {worst:.2e} "
                          f"(tol {tol:g})"), worst


def main() -> int:
    print(f"Reconciling R and Python draft-model implementations "
          f"(point estimates tol {TOL:g}; bootstrap endpoints {BOOT_TOL})\n")
    all_ok = True
    exact_worst = 0.0
    rows = []
    for py_name, r_name, keys, cols, text, tol, row_filter in TABLES:
        ok, msg, worst = compare(py_name, r_name, keys, cols, text, tol,
                                 row_filter)
        if tol == TOL:
            exact_worst = max(exact_worst, worst)
        all_ok &= ok
        kind = "point estimates" if tol == TOL else "bootstrap endpoints"
        label = py_name + ("" if tol == TOL else " (bootstrap endpoints)")
        print(f"  {'PASS' if ok else 'FAIL'}  {label:44s} {msg}")
        rows.append((py_name, kind, worst, tol, ok))
    # The observed agreement, as a table the README Findings read from.
    pl.DataFrame(rows, schema=["table", "kind", "max_abs_diff", "tolerance",
                               "passed"], orient="row").write_csv(
        OUT / "reconcile_summary.csv")
    print(f"\nlargest point-estimate difference: {exact_worst:.1e}")
    print("\n" + ("ALL CHECKS PASS" if all_ok else "MISMATCHES FOUND"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
