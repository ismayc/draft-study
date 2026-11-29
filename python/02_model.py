"""Draft model: does college production add information beyond draft position?

The draft pick itself is the scouting consensus — the strongest single
predictor of NBA outcomes and the right baseline to beat. So the study fits
two logistic models of "rotation player within three seasons":

  M0  log(pick) only                      (the scouts)
  M1  log(pick) + college production      (the scouts plus the numbers)

and asks how much the college numbers move out-of-sample discrimination and
log-loss on draft classes the model never saw (train 2011-2018, test
2019-2022). Outcome: >= 2,000 NBA minutes within three seasons of the draft
(a season of real rotation minutes), joined by NBA PERSON_ID — the only name
matching anywhere is Torvik <-> DraftHistory, and it is gated.

Same hand-rolled IRLS as ../shot-quality-study, mirrored in ../R/02_model.R.

Run: python python/02_model.py    (after 01_harvest.py)
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "output"
FIG = ROOT / "figures"

TRAIN_YEARS = range(2011, 2019)
TEST_YEARS = range(2019, 2023)
ROTATION_MIN = 2000.0        # NBA minutes within 3 seasons of the draft
CLASS_NUM = {"Fr": 1, "So": 2, "Jr": 3, "Sr": 4}

# Uncertainty and robustness settings, mirrored in R/functions.R.
# Bootstrap draws and seed: each language draws its own resamples, so
# interval endpoints reconcile within a tolerance, not exactly.
N_BOOT = 2000
SEED = 20261128
CI_LEVEL = 0.95
# Random-row split check: fold = PERSON_ID mod CV_FOLDS, an arbitrary
# assignment unrelated to draft class that both languages reproduce exactly.
CV_FOLDS = 5
# Pick bands for the observed-versus-fitted check on the pick curve.
PICK_BANDS = [(1, 3), (4, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60)]
# How many players to list at each end of the college-stats shift ranking.
N_SHIFT = 10

FEATURES = ["log_pick", "age", "ht_in", "obpm", "dbpm", "usg", "ts_per",
            "orb_per", "drb_per", "ast_per", "to_per", "blk_per", "stl_per",
            "three_a_pg", "ftr", "class_num"]

# Torvik registers formal names; the NBA registers the name the player goes
# by. The alias table is a committed CSV shared with R/02_model.R, one reason
# per row (names in normalized norm_name form). A row with a torvik_year also
# admits that one Torvik (name, year) row despite a blank pick column.
# Draftees who match nothing on purpose are in draft_join_allowlist.csv, and
# 05_join_gate.py fails on any other unmatched 2011-2022 college draftee.
ALIAS_FILE = DATA / "draft_name_aliases.csv"
ALLOWLIST_FILE = DATA / "draft_join_allowlist.csv"


def load_aliases() -> tuple[dict[str, str], set[str]]:
    """(torvik name -> draft-history name, {'name|year' keys admitted with a
    blank pick})."""
    t = pl.read_csv(ALIAS_FILE, infer_schema_length=0)
    aliases = dict(zip(t["torvik_name_n"], t["dh_name_n"]))
    admit = {f"{n}|{y}" for n, y in zip(t["torvik_name_n"], t["torvik_year"])
             if y}
    return aliases, admit


NICKNAME_ALIASES, ADMIT_BLANK_PICK = load_aliases()


def norm_name(name: str) -> str:
    """Fold case/diacritics, drop punctuation and generational suffixes so
    'Gary Trent Jr.' and 'Gary Trent' collide on purpose."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = "".join(c for c in s.lower() if c.isalpha() or c == " ")
    parts = [p for p in s.split() if p not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    return " ".join(parts)


def ht_inches(ht: str) -> float | None:
    """'6-10' -> 82.0; None when unparseable."""
    try:
        feet, inches = ht.split("-")
        return float(int(feet) * 12 + int(inches))
    except (ValueError, AttributeError):
        return None


def age_at_draft(dob: str, draft_year: int) -> float | None:
    """Age in years on draft night (approximated as June 25 of draft year)."""
    try:
        y, m, d = (int(x) for x in dob.split("-"))
    except (ValueError, AttributeError):
        return None
    return (draft_year - y) + (6 - m) / 12 + (25 - d) / 365


def logistic_irls(X: np.ndarray, y: np.ndarray, *, ridge: float = 1e-8,
                  tol: float = 1e-10, max_iter: int = 50) -> np.ndarray:
    """Identical algorithm to shot-quality-study; see that study's docs."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-(X @ beta)))
        w = p * (1.0 - p)
        H = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def predict(X: np.ndarray, beta: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(X @ beta)))


def auc(pred: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUC with average ranks for ties — the same closed form
    in both languages, so it reconciles exactly."""
    order = np.argsort(pred, kind="stable")
    ranks = np.empty(len(pred))
    sorted_pred = pred[order]
    i = 0
    while i < len(pred):
        j = i
        while j + 1 < len(pred) and sorted_pred[j + 1] == sorted_pred[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    return (float(ranks[y == 1].sum()) - n1 * (n1 + 1) / 2) / (n0 * n1)


def log_loss(pred: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(pred, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def quintile_calibration(pred: np.ndarray, y: np.ndarray) -> pl.DataFrame:
    order = np.argsort(np.round(pred, 10), kind="stable")
    q = np.empty(len(pred), dtype=int)
    q[order] = (np.arange(len(pred)) * 5) // len(pred)
    return (pl.DataFrame({"quintile": q + 1, "pred": pred, "y": y})
            .group_by("quintile")
            .agg(n=pl.len(), mean_pred=pl.col("pred").mean(),
                 actual=pl.col("y").mean())
            .sort("quintile"))


def design(frame: pl.DataFrame, features: list[str]) -> np.ndarray:
    return np.column_stack([np.ones(frame.height)]
                           + [frame[f].to_numpy() for f in features])


def wilson(k: int, n: int, level: float = CI_LEVEL) -> tuple[float, float]:
    """Wilson score interval for a proportion k / n."""
    from statistics import NormalDist
    z = NormalDist().inv_cdf(0.5 + level / 2)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def percentile_ci(draws: np.ndarray, level: float = CI_LEVEL) -> tuple[float, float]:
    """Percentile interval (linear interpolation, R quantile type 7)."""
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return float(lo), float(hi)


def out_of_fold(df: pl.DataFrame, features: list[str],
                fold: np.ndarray) -> np.ndarray:
    """Out-of-fold predictions: each fold scored by a model fit on the rest."""
    X, y = design(df, features), df["rotation"].to_numpy().astype(float)
    pred = np.empty(df.height)
    for k in np.unique(fold):
        held = fold == k
        pred[held] = predict(X[held], logistic_irls(X[~held], y[~held]))
    return pred


def split_comparison(df: pl.DataFrame, m0: dict, m1: dict) -> pl.DataFrame:
    """The same two models scored four ways: in sample on the training
    classes, a random-row split, leave-one-class-out, and the era holdout.
    Answers whether the null depends on how the split is drawn."""
    y = df["rotation"].to_numpy().astype(float)
    rows = [("in_sample_train", "in sample (fit and scored on train classes)",
             m0["train_auc"], m1["train_auc"], m0["train_logloss"],
             m1["train_logloss"])]
    folds = {
        "random_rows": ("random-row split (fold = PERSON_ID mod "
                        f"{CV_FOLDS}), all classes",
                        df["PERSON_ID"].to_numpy() % CV_FOLDS),
        "leave_one_class_out": ("leave one draft class out, all classes",
                                df["SEASON"].to_numpy()),
    }
    for key, (label, fold) in folds.items():
        p0 = out_of_fold(df, ["log_pick"], fold)
        p1 = out_of_fold(df, FEATURES, fold)
        rows.append((key, label, auc(p0, y), auc(p1, y), log_loss(p0, y),
                     log_loss(p1, y)))
    rows.append(("era_holdout", "era holdout (train 2011-2018, test 2019-2022)",
                 m0["test_auc"], m1["test_auc"], m0["test_logloss"],
                 m1["test_logloss"]))
    out = pl.DataFrame(rows, schema=["split", "label", "auc_pick_only",
                                     "auc_pick_plus_college",
                                     "logloss_pick_only",
                                     "logloss_pick_plus_college"], orient="row")
    return out.with_columns(
        auc_gain=pl.col("auc_pick_plus_college") - pl.col("auc_pick_only"))


def bootstrap_test(m0: dict, m1: dict, rng: np.random.Generator) -> pl.DataFrame:
    """Player bootstrap of the held-out classes: resample the test players
    with replacement and rescore the fixed predictions. The difference rows
    are paired (the same resample for both models)."""
    y, a, b = m0["y_test"], m0["pred_test"], m1["pred_test"]
    n = len(y)
    draws = np.empty((N_BOOT, 5))
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yi, ai, bi = y[idx], a[idx], b[idx]
        a0, a1 = auc(ai, yi), auc(bi, yi)
        l0, l1 = log_loss(ai, yi), log_loss(bi, yi)
        draws[i] = (a0, a1, a1 - a0, l0, l1 - l0)
    est = (m0["test_auc"], m1["test_auc"], m1["test_auc"] - m0["test_auc"],
           m0["test_logloss"], m1["test_logloss"] - m0["test_logloss"])
    names = ["test_auc_pick_only", "test_auc_pick_plus_college",
             "test_auc_gain", "test_logloss_pick_only", "test_logloss_change"]
    rows = []
    for j, name in enumerate(names):
        lo, hi = percentile_ci(draws[:, j])
        rows.append((name, est[j], lo, hi, "test player", N_BOOT))
    return pl.DataFrame(rows, schema=["stat", "estimate", "lo", "hi", "unit",
                                      "draws"], orient="row")


def coin_flip_pick(curve: np.ndarray) -> int:
    """First pick (1-based) whose curve value is closest to one half."""
    return int(np.argmin(np.abs(curve - 0.5))) + 1


def bootstrap_curve(df: pl.DataFrame, rng: np.random.Generator
                    ) -> tuple[pl.DataFrame, tuple[float, float]]:
    """Player bootstrap of the training classes: refit the pick-only model on
    each resample, keep the curve over picks 1-60 and its coin-flip pick."""
    train = df.filter(pl.col("SEASON").is_in(list(TRAIN_YEARS)))
    X, y = design(train, ["log_pick"]), train["rotation"].to_numpy().astype(float)
    grid = np.column_stack([np.ones(60), np.log(np.arange(1, 61))])
    n = train.height
    curves = np.empty((N_BOOT, 60))
    flips = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        c = predict(grid, logistic_irls(X[idx], y[idx]))
        curves[i], flips[i] = c, coin_flip_pick(c)
    q = np.quantile(curves, [(1 - CI_LEVEL) / 2, (1 + CI_LEVEL) / 2], axis=0)
    band = pl.DataFrame({"pick": np.arange(1, 61), "lo": q[0], "hi": q[1]})
    return band, percentile_ci(flips)


def pick_bands(df: pl.DataFrame, beta0: np.ndarray) -> pl.DataFrame:
    """Observed rotation rate by pick band (all classes, Wilson interval)
    next to the pick-only curve's mean fitted value for the same players."""
    fitted = predict(design(df, ["log_pick"]), beta0)
    f = df.with_columns(fitted=pl.Series(fitted))
    rows = []
    for lo, hi in PICK_BANDS:
        b = f.filter(pl.col("OVERALL_PICK").is_between(lo, hi))
        k, n = int(b["rotation"].sum()), b.height
        wl, wh = wilson(k, n)
        rows.append((f"{lo}-{hi}", lo, hi, n, k, k / n, wl, wh,
                     float(b["fitted"].mean())))
    return pl.DataFrame(rows, schema=["band", "pick_lo", "pick_hi", "n",
                                      "made", "observed", "obs_lo", "obs_hi",
                                      "fitted"], orient="row")


def match_draftees() -> dict:
    """Join Torvik final college seasons to DraftHistory by normalized name.
    Returns the frames the gate and build_dataset share: `college` (every
    2011-2022 college draftee), `by_name`, `joined`, and `final`."""
    tv = pl.read_csv(DATA / "torvik_2011_2022.csv", infer_schema_length=0)
    tv = tv.with_columns(
        pl.col("year").cast(pl.Int64),
        raw_n=pl.col("player_name").map_elements(norm_name,
                                                 return_dtype=pl.String))
    # Torvik's pick column filters to drafted players; a few drafted players
    # have it blank, and the alias table admits those rows by (name, year).
    admit = (pl.col("raw_n") + "|" + pl.col("year").cast(pl.String)
             ).is_in(sorted(ADMIT_BLANK_PICK))
    picked = (tv.filter((pl.col("pick") != "") | admit)
              .with_columns(pick=pl.col("pick").cast(pl.Int64, strict=False)))
    final = (picked.sort("year")
             .group_by("pid", maintain_order=True).last()
             .with_columns(name_n=pl.col("raw_n").replace(NICKNAME_ALIASES)))

    dh = (pl.read_csv(DATA / "draft_history.csv")
          .filter(pl.col("SEASON").is_between(2011, 2022))
          .with_columns(name_n=pl.col("PLAYER_NAME")
                        .map_elements(norm_name, return_dtype=pl.String)))
    college = dh.filter(pl.col("ORGANIZATION_TYPE") == "College/University")

    by_name = final.join(dh.select("name_n", "PERSON_ID", "SEASON",
                                   "OVERALL_PICK", "ORGANIZATION_TYPE"),
                         on="name_n", how="inner")
    # A name colliding across classes joins twice; keep the row whose final
    # college season matches the draft season. (Torvik finals belonging to
    # 2023+ draftees never reach by_name: their draft record is outside the
    # 2011-2022 window.)
    joined = by_name.filter(pl.col("year") == pl.col("SEASON"))
    return {"final": final, "dh": dh, "college": college,
            "by_name": by_name, "joined": joined}


def build_dataset() -> tuple[pl.DataFrame, dict[str, float]]:
    """Join Torvik final college seasons to draft picks to NBA minutes;
    returns the modeling frame plus the match diagnostics the gates use."""
    m = match_draftees()
    final, college = m["final"], m["college"]
    by_name, joined = m["by_name"], m["joined"]

    year_agree = joined.height / by_name.height
    lottery = college.filter(pl.col("OVERALL_PICK") <= 14)
    lottery_matched = lottery.join(joined.select("PERSON_ID"), on="PERSON_ID",
                                   how="semi").height / lottery.height

    mins = pl.concat([
        pl.read_csv(p).with_columns(
            start_year=pl.lit(int(p.stem.split("_")[1][:4])))
        for p in sorted((DATA / "nba_min").glob("min_*.csv"))])
    first3 = (joined.select("PERSON_ID", "SEASON")
              .join(mins.rename({"PLAYER_ID": "PERSON_ID"}),
                    on="PERSON_ID", how="left")
              .filter((pl.col("start_year") >= pl.col("SEASON"))
                      & (pl.col("start_year") <= pl.col("SEASON") + 2))
              .group_by("PERSON_ID").agg(min3=pl.col("MIN").sum()))

    df = (joined.join(first3, on="PERSON_ID", how="left")
          .with_columns(pl.col("min3").fill_null(0.0))
          .with_columns(
              rotation=(pl.col("min3") >= ROTATION_MIN).cast(pl.Int64),
              log_pick=pl.col("OVERALL_PICK").cast(pl.Float64).log(),
              ht_in=pl.col("ht").map_elements(ht_inches, return_dtype=pl.Float64),
              age=pl.struct("dob", "SEASON").map_elements(
                  lambda s: age_at_draft(s["dob"], s["SEASON"]),
                  return_dtype=pl.Float64),
              class_num=pl.col("yr").replace_strict(CLASS_NUM, default=None)
              .cast(pl.Float64),
              three_a_pg=pl.col("three_a").cast(pl.Float64)
              / pl.col("g").cast(pl.Float64))
          .with_columns(pl.col("obpm", "dbpm", "usg", "ts_per", "orb_per",
                               "drb_per", "ast_per", "to_per", "blk_per",
                               "stl_per", "ftr").cast(pl.Float64))
          .drop_nulls(FEATURES))

    diags = {"year_agree": year_agree, "lottery_matched": lottery_matched,
             "n_final": final.height, "n_model": df.height,
             "base_rate": float(df["rotation"].mean())}
    return df, diags


def fit_and_score(df: pl.DataFrame, features: list[str]) -> dict:
    train = df.filter(pl.col("SEASON").is_in(list(TRAIN_YEARS)))
    test = df.filter(pl.col("SEASON").is_in(list(TEST_YEARS)))
    Xtr = np.column_stack([np.ones(train.height)]
                          + [train[f].to_numpy() for f in features])
    Xte = np.column_stack([np.ones(test.height)]
                          + [test[f].to_numpy() for f in features])
    ytr = train["rotation"].to_numpy().astype(float)
    yte = test["rotation"].to_numpy().astype(float)
    beta = logistic_irls(Xtr, ytr)
    ptr, pte = predict(Xtr, beta), predict(Xte, beta)
    return {"beta": beta, "names": ["intercept"] + features,
            "train_auc": auc(ptr, ytr), "test_auc": auc(pte, yte),
            "train_logloss": log_loss(ptr, ytr),
            "test_logloss": log_loss(pte, yte),
            "pred_test": pte, "y_test": yte, "test": test}


def main() -> int:
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)

    df, diags = build_dataset()
    print(f"{diags['n_model']} drafted college players modeled "
          f"(base rate {diags['base_rate']:.3f})")
    df = df.sort("SEASON", "OVERALL_PICK", "PERSON_ID")
    df.select("PERSON_ID", "player_name", "team", "SEASON", "OVERALL_PICK",
              "min3", "rotation", *FEATURES).write_csv(OUT / "model_frame.csv")

    m0 = fit_and_score(df, ["log_pick"])
    m1 = fit_and_score(df, FEATURES)

    pl.DataFrame({"term": m1["names"], "coef": m1["beta"]}).write_csv(
        OUT / "coefficients_m1.csv")
    pl.DataFrame({"term": m0["names"], "coef": m0["beta"]}).write_csv(
        OUT / "coefficients_m0.csv")

    metrics = pl.DataFrame({
        "model": ["pick_only", "pick_plus_college"],
        "train_auc": [m0["train_auc"], m1["train_auc"]],
        "test_auc": [m0["test_auc"], m1["test_auc"]],
        "train_logloss": [m0["train_logloss"], m1["train_logloss"]],
        "test_logloss": [m0["test_logloss"], m1["test_logloss"]],
    })
    metrics.write_csv(OUT / "metrics.csv")
    print(metrics)

    quintile_calibration(m1["pred_test"], m1["y_test"]).write_csv(
        OUT / "calibration_test.csv")
    quintile_calibration(m0["pred_test"], m0["y_test"]).write_csv(
        OUT / "calibration_test_m0.csv")

    # Every test player's forecast from the pick alone and from the pick
    # plus college stats. shift > 0: the college stats raised the forecast.
    (m1["test"]
     .with_columns(p_pick_only=pl.Series(m0["pred_test"]),
                   p_pick_plus_college=pl.Series(m1["pred_test"]))
     .select("PERSON_ID", "player_name", "SEASON", "OVERALL_PICK", "min3",
             "rotation", "p_pick_only", "p_pick_plus_college")
     .with_columns(shift=pl.col("p_pick_plus_college") - pl.col("p_pick_only"))
     .sort("shift", "PERSON_ID", descending=[True, False])
     .write_csv(OUT / "test_predictions.csv"))

    split_comparison(df, m0, m1).write_csv(OUT / "split_comparison.csv")
    pick_bands(df, m0["beta"]).write_csv(OUT / "pick_bands.csv")

    rng = np.random.default_rng(SEED)
    boot = bootstrap_test(m0, m1, rng)
    band, flip_ci = bootstrap_curve(df, rng)

    checks = pl.DataFrame({
        "check": [
            "inferred draft year agrees with DraftHistory (share of name matches)",
            "lottery picks from colleges matched to Torvik",
            "base rate of rotation outcome in a sane band",
            "pick-only test AUC beats coin flip decisively",
        ],
        "value": [diags["year_agree"], diags["lottery_matched"],
                  diags["base_rate"], m0["test_auc"]],
        "threshold": [0.97, 0.98, 0.25, 0.65],
        "direction": [">=", ">=", ">=", ">="],
    }).with_columns(passed=pl.col("value") >= pl.col("threshold"))
    # base rate also bounded above
    checks = checks.vstack(pl.DataFrame({
        "check": ["base rate bounded above"],
        "value": [diags["base_rate"]], "threshold": [0.60],
        "direction": ["<="], "passed": [diags["base_rate"] <= 0.60]}))
    checks.write_csv(OUT / "validation.csv")
    print(checks)

    import plotly.graph_objects as go
    picks = np.arange(1, 61, dtype=float)
    curve = predict(np.column_stack([np.ones(60), np.log(picks)]), m0["beta"])
    # The curve as a committed table, so the prose's pick-1 value and
    # coin-flip pick are bound to cells rather than recomputed for a figure.
    gap = np.abs(curve - 0.5)
    pl.DataFrame({"pick": picks.astype(int), "p_rotation": curve,
                  "coin_flip": (gap == gap.min()).astype(int)}).write_csv(OUT / "pick_curve.csv")
    band.write_csv(OUT / "pick_curve_band.csv")
    cf = int(picks[gap.argmin()])
    intervals = boot.vstack(pl.DataFrame(
        [("coin_flip_pick", float(cf), flip_ci[0], flip_ci[1], "train player",
          N_BOOT)],
        schema=boot.schema, orient="row"))
    intervals.write_csv(OUT / "intervals.csv")
    print(intervals)

    bands = pl.read_csv(OUT / "pick_bands.csv")
    f = go.Figure()
    # Bootstrap band (light fill, under 50% opaque) behind the fitted curve.
    f.add_trace(go.Scatter(x=picks, y=band["hi"], mode="lines",
                           line=dict(width=0), hoverinfo="skip",
                           showlegend=False))
    f.add_trace(go.Scatter(x=picks, y=band["lo"], mode="lines",
                           line=dict(width=0), fill="tonexty",
                           fillcolor="rgba(30,58,95,0.18)", hoverinfo="skip",
                           name=f"{CI_LEVEL:.0%} bootstrap band"))
    f.add_trace(go.Scatter(x=picks, y=curve, mode="lines",
                           line=dict(color="#1E3A5F", width=2.5),
                           name="fitted from pick alone",
                           hovertemplate="pick %{x}: %{y:.0%}<extra></extra>"))
    mid = (bands["pick_lo"] + bands["pick_hi"]) / 2
    f.add_trace(go.Scatter(
        x=mid, y=bands["observed"], mode="markers",
        marker=dict(color="#C8102E", size=7),
        error_y=dict(type="data", symmetric=False,
                     array=bands["obs_hi"] - bands["observed"],
                     arrayminus=bands["observed"] - bands["obs_lo"],
                     color="#C8102E", thickness=1.2, width=3),
        name="observed share, by pick band",
        customdata=np.column_stack([bands["band"], bands["made"], bands["n"]]),
        hovertemplate=("picks %{customdata[0]}: %{customdata[1]} of "
                       "%{customdata[2]} (%{y:.0%})<extra></extra>")))
    # Mark the point the story reads off the curve: where it reaches a coin flip.
    f.add_hline(y=0.5, line=dict(color="#898781", width=1, dash="dash"))
    # Label placed down and to the left, in the empty area under the curve,
    # with an arrow to the crossing, so it sits on no line, band, or point.
    f.add_annotation(x=cf, y=0.5, text=f"coin flip at pick {cf}", showarrow=True,
                     arrowhead=0, arrowwidth=1, arrowcolor="#898781",
                     ax=-70, ay=70)
    f.update_layout(title=f"Rotation odds fall steeply from the top pick and reach a "
                    f"coin flip at pick {cf}<br><sup>P(2,000+ NBA minutes in 3 "
                    "seasons) by pick, pick-only model fit on 2011-2018</sup>",
                    xaxis_title="overall pick", yaxis_title="P(rotation)",
                    yaxis=dict(range=[0, 1.05]),
                    legend=dict(x=0.99, y=0.99, xanchor="right", yanchor="top",
                                bgcolor="rgba(255,255,255,0.85)"),
                    template="plotly_white")
    f.write_html(FIG / "fig1_pick_curve_py.html", include_plotlyjs="cdn")

    ok = bool(checks["passed"].all())
    print("VALIDATION PASSED" if ok else "VALIDATION FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
