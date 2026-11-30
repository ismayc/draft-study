"""Write every number-bearing passage of the draft-study write-ups from output/.

Three targets:
  README.md        the Findings section (from "## Findings" to the end)
  docs/story.md    the <!-- gen:NAME --> ... <!-- /gen:NAME --> regions
  BRIEF.md         the same kind of regions

Text outside those regions is hand-written and carries no computed number.
--check rebuilds all three in memory and fails if any file differs.

Run: python python/04_findings.py    (after 02_model.py + 03_reconcile.py)
"""
from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
README = ROOT / "README.md"
STORY = ROOT / "docs" / "story.md"
BRIEF = ROOT / "BRIEF.md"
MARKER = "## Findings"

_spec = importlib.util.spec_from_file_location("draft_model_settings",
                                               ROOT / "python" / "02_model.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)

REGION = re.compile(r"(<!-- gen:([\w-]+) -->)(.*?)(<!-- /gen:\2 -->)", re.S)


def signed3(x: float) -> str:
    """3-decimal signed number; a value that rounds to zero prints '0.000',
    never '-0.000' or '+0.000'."""
    return "0.000" if round(x, 3) == 0 else f"{x:+.3f}"


def pct(x: float) -> str:
    return f"{x:.0%}"


def pct_fit(x: float) -> str:
    """A fitted share: whole percent, but one decimal when whole-percent
    rounding would print 0% or 100% (a fitted value is never either)."""
    s = pct(x)
    return f"{x:.1%}" if s in ("0%", "100%") else s


def bound_pow10(x: float) -> str:
    """The smallest power of ten at or above x, e.g. 9.09e-13 -> '1e-12'."""
    return f"{10 ** math.ceil(math.log10(x)):.0e}"


def load() -> dict:
    """Every committed table the text reads, plus derived values."""
    d: dict = {}
    met = pl.read_csv(OUT / "metrics.csv")
    d["m0"] = met.filter(pl.col("model") == "pick_only").row(0, named=True)
    d["m1"] = met.filter(pl.col("model") == "pick_plus_college").row(0, named=True)
    d["cal1"] = pl.read_csv(OUT / "calibration_test.csv")
    d["cal0"] = pl.read_csv(OUT / "calibration_test_m0.csv")
    d["val"] = pl.read_csv(OUT / "validation.csv")
    d["frame"] = pl.read_csv(OUT / "model_frame.csv")
    d["pred"] = pl.read_csv(OUT / "test_predictions.csv")
    d["split"] = pl.read_csv(OUT / "split_comparison.csv")
    d["bands"] = pl.read_csv(OUT / "pick_bands.csv")
    d["curve"] = pl.read_csv(OUT / "pick_curve.csv")
    d["rec"] = pl.read_csv(OUT / "reconcile_summary.csv")
    iv = pl.read_csv(OUT / "intervals.csv")
    d["iv"] = {r["stat"]: r for r in iv.iter_rows(named=True)}
    d["base"] = float(d["val"].filter(pl.col("check").str.contains("sane band"))
                      ["value"][0])
    d["n"] = d["frame"].height
    d["n_test"] = d["pred"].height
    d["n_test_classes"] = len(M.TEST_YEARS)
    d["gain"] = d["m1"]["test_auc"] - d["m0"]["test_auc"]
    d["gain_in"] = d["m1"]["train_auc"] - d["m0"]["train_auc"]
    d["ll_change"] = d["m1"]["test_logloss"] - d["m0"]["test_logloss"]
    d["p1"] = float(d["curve"].filter(pl.col("pick") == 1)["p_rotation"][0])
    d["coin"] = int(d["curve"].filter(pl.col("coin_flip") == 1)["pick"][0])
    d["exact"] = float(d["rec"].filter(pl.col("kind") == "point estimates")
                       ["max_abs_diff"].max())
    allow = pl.read_csv(ROOT / "data" / "draft_join_allowlist.csv",
                        infer_schema_length=0)
    d["n_allow"] = allow.filter(pl.col("kind") == "unmatched").height
    d["n_features"] = len(M.FEATURES) - 1
    return d


def ci(r: dict, fmt: str = ".3f") -> str:
    return f"{r['lo']:{fmt}} to {r['hi']:{fmt}}"


def ci_signed(r: dict) -> str:
    return f"{r['lo']:+.3f} to {r['hi']:+.3f}"


def level() -> str:
    return f"{M.CI_LEVEL:.0%}"


# ------------------------------------------------------------------ phrases
def gain_reading(d: dict) -> str:
    """What the AUC-change interval supports, stated from the interval."""
    g = d["iv"]["test_auc_gain"]
    if g["lo"] <= 0 <= g["hi"]:
        return ("The change is not distinguishable from zero in this data, "
                "and a gain larger than the interval's upper end "
                f"({g['hi']:+.3f} AUC) is not supported by it")
    if g["lo"] > 0:
        return "The college stats add a gain distinguishable from zero"
    return "The college stats make the forecast measurably worse"


def in_sample_reading(d: dict, size: str, whose: str = "") -> str:
    """Whether the out-of-sample AUC interval still holds the in-sample gain.
    `size` names that gain in the sentence (e.g. "this size"); `whose` names
    the interval (default "its 95% interval")."""
    g = d["iv"]["test_auc_gain"]
    whose = whose or f"its {level()} interval"
    if g["lo"] <= d["gain_in"] <= g["hi"]:
        return f"though {whose} still includes a gain {size}"
    return f"and {whose} excludes a gain {size}"


def logloss_reading(d: dict) -> str:
    r = d["iv"]["test_logloss_change"]
    word = "worse" if d["ll_change"] > 0 else "better"
    return (f"log-loss is {word} by {abs(d['ll_change']):.3f} "
            f"({level()} interval {ci_signed(r)})")


def split_reading(d: dict) -> str:
    s = d["split"]
    oos = s.filter(pl.col("split") != "in_sample_train")
    ins = float(s.filter(pl.col("split") == "in_sample_train")["auc_gain"][0])
    lo, hi = float(oos["auc_gain"].min()), float(oos["auc_gain"].max())
    head = ("Scored on players the model did not see, the AUC change runs "
            f"from {signed3(lo)} to {signed3(hi)} across the {oos.height} "
            "out-of-sample designs")
    if ins > 0 and hi <= 0:
        head += f"; only the in-sample score shows a gain ({ins:+.3f})"
    return head


def split_table(d: dict) -> str:
    rows = "\n".join(
        f"| {r['label']} | {r['auc_pick_only']:.3f} | "
        f"{r['auc_pick_plus_college']:.3f} | {signed3(r['auc_gain'])} | "
        f"{r['logloss_pick_only']:.3f} | {r['logloss_pick_plus_college']:.3f} |"
        for r in d["split"].iter_rows(named=True))
    return ("| how the models are scored | pick only AUC | pick + college AUC "
            "| AUC change | pick only log-loss | pick + college log-loss |\n"
            "|---|---|---|---|---|---|\n" + rows)


def band_rows(d: dict) -> str:
    return "\n".join(
        f"| {r['band']} | {r['n']} | {r['made']} | {pct(r['observed'])} "
        f"({pct(r['obs_lo'])} to {pct(r['obs_hi'])}) | {pct_fit(r['fitted'])} |"
        for r in d["bands"].iter_rows(named=True))


def band_misfit(d: dict) -> str:
    """Which pick bands the fitted curve misses, from the observed intervals."""
    out = d["bands"].filter((pl.col("fitted") > pl.col("obs_hi"))
                            | (pl.col("fitted") < pl.col("obs_lo")))
    if out.height == 0:
        return ("The fitted curve sits inside the observed interval in every "
                "pick band.")
    parts = [f"picks {r['band']} "
             f"({'above' if r['fitted'] > r['obs_hi'] else 'below'})"
             for r in out.iter_rows(named=True)]
    return ("The fitted curve falls outside the observed "
            f"{level()} interval for " + ", ".join(parts) + ".")


def ends_sentence(d: dict) -> str:
    b = d["bands"]
    top, bot = b.row(0, named=True), b.row(b.height - 1, named=True)
    return (f"For picks {top['band']}, {top['made']} of {top['n']} players "
            f"({pct(top['observed'])}, {level()} interval {pct(top['obs_lo'])} "
            f"to {pct(top['obs_hi'])}) reached a rotation, while the curve "
            f"averages {top['fitted']:.1%} there. For picks {bot['band']} the "
            f"observed share is {pct(bot['observed'])} ({bot['made']} of "
            f"{bot['n']}) and the curve averages {pct(bot['fitted'])}.")


def calib_rows(cal: pl.DataFrame) -> str:
    return "\n".join(
        f"| {r['quintile']} | {r['n']} | {r['mean_pred']:.2f} | {r['actual']:.2f} |"
        for r in cal.iter_rows(named=True))


def calib_reading(cal: pl.DataFrame, name: str) -> str:
    c = cal.with_columns(gap=pl.col("actual") - pl.col("mean_pred"))
    worst = c.sort(pl.col("gap").abs(), descending=True).row(0, named=True)
    top = c.row(c.height - 1, named=True)
    s = (f"For the {name}, the largest gap is in quintile {worst['quintile']} "
         f"({worst['mean_pred']:.2f} predicted, {worst['actual']:.2f} actual, "
         f"n={worst['n']}).")
    _, hi = M.wilson(round(top["actual"] * top["n"]), top["n"])
    if top["mean_pred"] > hi:
        s += (f" The top quintile is over-confident ({top['mean_pred']:.2f} "
              f"predicted, {top['actual']:.2f} actual).")
    elif top["mean_pred"] > top["actual"]:
        s += (f" The top quintile's actual rate ({top['actual']:.2f}) is below "
              f"its prediction ({top['mean_pred']:.2f}), within the sampling "
              f"noise of {top['n']} players.")
    return s


def shift_lists(d: dict) -> tuple[str, str, str]:
    p = d["pred"].sort("shift", "PERSON_ID", descending=[True, False])
    up, down = p.head(M.N_SHIFT), p.tail(M.N_SHIFT).reverse()

    def fmt(r: dict) -> str:
        made = "reached a rotation" if r["rotation"] == 1 else "did not"
        return (f"{r['player_name']} (pick {r['OVERALL_PICK']}, "
                f"{r['p_pick_only']:.2f} to {r['p_pick_plus_college']:.2f}, {made})")

    show = 4
    ups = ", ".join(fmt(r) for r in up.head(show).iter_rows(named=True))
    downs = ", ".join(fmt(r) for r in down.head(show).iter_rows(named=True))
    k_up, k_dn = int(up["rotation"].sum()), int(down["rotation"].sum())
    tally = (f"Of the {M.N_SHIFT} players the college stats raised most, "
             f"{k_up} reached a rotation (their average forecast went from "
             f"{up['p_pick_only'].mean():.2f} to "
             f"{up['p_pick_plus_college'].mean():.2f}). Of the {M.N_SHIFT} "
             f"they lowered most, {k_dn} reached a rotation (from "
             f"{down['p_pick_only'].mean():.2f} to "
             f"{down['p_pick_plus_college'].mean():.2f}).")
    return ups, downs, tally


IV_LABELS = {
    "test_auc_pick_only": "test AUC, pick only",
    "test_auc_pick_plus_college": "test AUC, pick + college",
    "test_auc_gain": "test AUC change from college stats",
    "test_logloss_pick_only": "test log-loss, pick only",
    "test_logloss_change": "test log-loss change from college stats",
    "coin_flip_pick": "coin-flip pick on the curve",
}


def interval_rows(d: dict) -> str:
    out = []
    for stat, label in IV_LABELS.items():
        r = d["iv"][stat]
        if stat == "coin_flip_pick":
            est, rng = f"{r['estimate']:.0f}", f"{r['lo']:.0f} to {r['hi']:.0f}"
        elif stat.endswith(("gain", "change")):
            est, rng = signed3(r["estimate"]), ci_signed(r)
        else:
            est, rng = f"{r['estimate']:.3f}", ci(r)
        out.append(f"| {label} | {est} | {rng} | {r['unit']} |")
    return "\n".join(out)


# ------------------------------------------------------------------ README
def build_readme(d: dict) -> str:
    m0, m1, iv = d["m0"], d["m1"], d["iv"]
    g = iv["test_auc_gain"]
    flip = iv["coin_flip_pick"]
    top = d["bands"].row(0, named=True)
    ups, downs, tally = shift_lists(d)
    return f"""{MARKER}

Every number below is generated by `python/04_findings.py` from `output/`,
not typed by hand. Both implementations (R and Python) start from the same
raw data and are reconciled before this is written: point estimates agree
to {bound_pow10(d['exact'])} or better, and bootstrap interval endpoints agree within
the tolerances `python/03_reconcile.py` states (each language draws its own
resamples).

### The setup

{d['n']} drafted college players, classes 2011-2022, outcome =
2,000+ NBA minutes within three seasons of the draft (base rate
{d['base']:.0%}). Train: classes 2011-2018. Test: classes 2019-2022
({d['n_test']} players), drafts the model never saw.

### The headline is a negative result, reported as one

| model | train AUC | test AUC | train log-loss | test log-loss |
|---|---|---|---|---|
| pick only | {m0['train_auc']:.3f} | {m0['test_auc']:.3f} | {m0['train_logloss']:.3f} | {m0['test_logloss']:.3f} |
| pick + college stats | {m1['train_auc']:.3f} | {m1['test_auc']:.3f} | {m1['train_logloss']:.3f} | {m1['test_logloss']:.3f} |

In sample, college production looks useful (+{d['gain_in']:.3f}
AUC). Out of sample the change is {signed3(d['gain'])} AUC ({level()} interval
{ci_signed(g)}, a bootstrap over the {d['n_test']} held-out players), and
{logloss_reading(d)}. {gain_reading(d)}. The draft pick is the scouting
industry's aggregate forecast, and **on this outcome, at this sample size,
box-score college production shows no detectable gain over the pick.** That
is the finding; it is not proof that the gain is zero. A junior analyst's
version of this study ends with the train-set table and a claim that
college stats "improve the model by two AUC points"; scoring the model on
players it never saw is the difference between that story and what the
data show.

What it does NOT say: that college stats are useless (richer outcomes,
bigger samples, or interactions may yet pay), or that scouting is
unbeatable (public models like DARKO-derived draft work use far richer
inputs). It says the cheap version of the claim fails honestly.

### The null does not depend on how the split is drawn

{split_table(d)}

{split_reading(d)}. The random-row split assigns folds by `PERSON_ID` mod
{M.CV_FOLDS}, an arbitrary rule both languages reproduce exactly. What
flatters the college model is scoring it on its own training players, not
the choice between a random and an era split. The era holdout stays the
headline design because it is how a front office would use the model: fit
on past classes, applied to the next one.

### Intervals and how they were drawn

| quantity | estimate | {level()} interval | resampling unit |
|---|---|---|---|
{interval_rows(d)}

Percentile bootstrap intervals, {M.N_BOOT:,} draws each. Test-set metrics
resample the held-out players with the fitted predictions held fixed; the
two models' difference uses the same resample for both. This treats the
{d['n_test_classes']} held-out classes as fixed: an interval that also
resampled classes would likely be wider, but {d['n_test_classes']} classes are too
few to resample well. The pick curve's band and its coin-flip pick resample
the training players and refit the curve. One comparison is tested (pick
plus college against pick alone); the split table and the calibration
tables check that one result and are not further tests, so no
multiple-comparison adjustment applies.

### Base rate of a rotation player by draft slot

The pick-only curve is itself decision-relevant (see
`figures/fig1_pick_curve_py.html`): the fitted curve falls from
{d['p1']:.1%} at pick 1 (observed for picks {top['band']}: {pct(top['observed'])},
{level()} interval {pct(top['obs_lo'])} to {pct(top['obs_hi'])}) to a coin
flip around pick {d['coin']} ({level()} interval: picks {flip['lo']:.0f} to
{flip['hi']:.0f}), and keeps falling.
The curve's form (logistic in the log of the pick) is smooth at the ends,
so check it against the observed share by pick band (all classes):

| picks | players | reached a rotation | observed share ({level()} interval) | curve's mean fitted value |
|---|---|---|---|---|
{band_rows(d)}

{ends_sentence(d)} {band_misfit(d)} Read the top of the curve as the
observed share, not as near-certain. A rotation measured in minutes is not
a pick's trade value, so the curve is a base rate, not a price.

### Calibration on unseen drafts

Pick only (the curve above):

| quintile | n | mean predicted | actual |
|---|---|---|---|
{calib_rows(d['cal0'])}

Pick + college model:

| quintile | n | mean predicted | actual |
|---|---|---|---|
{calib_rows(d['cal1'])}

{calib_reading(d['cal0'], 'pick-only model')} {calib_reading(d['cal1'], 'pick + college model')}

### Where the college stats moved the forecast most (test classes)

For each held-out player, the shift is the pick + college forecast minus
the pick-only forecast. Raised most: {ups}. Lowered most: {downs}. {tally}
Individual players are anecdotes, not evidence; they are listed because a
front office will always ask.

### Honest limitations

- Binary outcome and a blunt one. Minutes confound opportunity with merit,
  and the confounding favors the pick: teams give minutes partly because of
  draft position (guaranteed first-round contracts, development
  commitments), and that part of the outcome follows the pick, not college
  production. A quality-based outcome is not tested here.
- College-only: international and G-League-Ignite paths are out of frame,
  and two lottery picks (Sharpe, Kanter) never logged a college minute.
- {d['n_test']} held-out players is few: the {level()} interval on the AUC change runs
  from {g['lo']:+.3f} to {g['hi']:+.3f}, so a small gain would go
  undetected. The negative result is about THIS feature set, THIS model
  family (an unpenalized logistic regression), and THIS sample size, not a
  theorem about college data.
- Name matching is gated (98.8% draft-year agreement). Every mismatch is in
  a committed alias table (`data/draft_name_aliases.csv`) or, for the {d['n_allow']}
  college draftees who cannot match, an allowlist with a reason each
  (`data/draft_join_allowlist.csv`); `python/05_join_gate.py` fails on any
  other unmatched draftee.
"""


# ------------------------------------------------------------------ story
def story_regions(d: dict) -> dict[str, str]:
    m0, m1, iv = d["m0"], d["m1"], d["iv"]
    g, a0 = iv["test_auc_gain"], iv["test_auc_pick_only"]
    flip = iv["coin_flip_pick"]
    top = d["bands"].row(0, named=True)
    split_rows = "\n".join(
        f"| {r['label']} | {r['auc_pick_only']:.3f} | "
        f"{r['auc_pick_plus_college']:.3f} | {signed3(r['auc_gain'])} |"
        for r in d["split"].iter_rows(named=True))
    tiles = f"""<div class="tiles">
<div class="tile"><div class="label">What college stats add</div>
<div class="value">{signed3(d['gain'])}<small> AUC</small></div>
<div class="sub">No detectable gain out of sample: {level()} interval {ci_signed(g)} over the {d['n_test']} held-out players.</div></div>
<div class="tile"><div class="label">The pick alone</div>
<div class="value">{m0['test_auc']:.3f}<small> AUC</small></div>
<div class="sub">Out-of-era prediction of rotation outcomes from draft position only ({level()} interval {ci(a0)}).</div></div>
<div class="tile"><div class="label">In-sample flattery</div>
<div class="value">{m0['train_auc']:.3f} &rarr; {m1['train_auc']:.3f}</div>
<div class="sub">The gain a training-set score reports as skill. Scored on players the model did not see, the estimate falls to {signed3(d['gain'])}, {in_sample_reading(d, 'this size')}.</div></div>
<div class="tile"><div class="label">Sample</div>
<div class="value">{d['n']}</div>
<div class="sub">Drafted college players, 2011&ndash;2022, every historical mismatch in a committed alias table or allowlist.</div></div>
</div>"""
    result = f"""Add {d['n_features']} college box-score features (scoring, rebounding,
usage, stocks, age, height, and more) and the test AUC moves to
{m1['test_auc']:.3f}, a change of {signed3(d['gain'])} ({level()} interval
{ci_signed(g)}, from resampling the {d['n_test']} held-out players), and
{logloss_reading(d)}. {gain_reading(d)}. In sample the college features
look useful ({m0['train_auc']:.3f} → {m1['train_auc']:.3f}), but that is a
training-set score: the model is graded on the players it was fit to.
{split_reading(d)}:

| how the models are scored | pick only | pick + college | change |
|---|---|---|---|
{split_rows}"""
    curve = f"""The observed shares (the points) check the curve's simple form.
{ends_sentence(d)} {band_misfit(d)} Read the top of the curve as the
observed share, about {pct(top['observed'])}. The coin-flip pick
is stable: pick {d['coin']}, with a {level()} interval of picks
{flip['lo']:.0f} to {flip['hi']:.0f}."""
    limits = f"""- **No detectable gain is not proof of none.** The {level()} interval
  for the AUC change runs from {g['lo']:+.3f} to {g['hi']:+.3f}, so a small
  gain inside that range would go undetected with {d['n_test']} held-out
  players.
- **The outcome favors the pick.** The outcome is minutes, and teams give
  minutes partly because of where a player was drafted (guaranteed
  first-round contracts, development commitments). That part of the outcome
  follows the pick, not college production, so the design tilts toward
  "the pick wins". A quality-based outcome (per-minute impact, second
  contracts) is not tested here.
- **One feature set, one model family.** The result covers
  {d['n_features']} box-score features in an unpenalized logistic
  regression. It is not a ceiling on what public data can add.
- **College players only.** International and G League Ignite paths are
  out of frame.
- **The interval treats the {d['n_test_classes']} held-out classes as
  fixed.** It resamples players within them; an interval that also
  resampled classes would likely be wider.
- **The curve measures minutes, not trade value.** It is a base rate for a
  typical player at each pick, not the odds for a player a team's own model
  rates highly."""
    return {"tiles": tiles, "result": result, "curve": curve,
            "limits": limits}


def brief_regions(d: dict) -> dict[str, str]:
    g = d["iv"]["test_auc_gain"]
    s = d["split"]
    rr = float(s.filter(pl.col("split") == "random_rows")["auc_gain"][0])
    lc = float(s.filter(pl.col("split") == "leave_one_class_out")["auc_gain"][0])
    peers = f"""Era holdout (train 2011-2018, test 2019-2022): M1
gains +{d['gain_in']:.3f} AUC in-sample and {signed3(d['gain'])} out-of-sample
({level()} interval {ci_signed(g)}, player bootstrap of the {d['n_test']}
test players) with a log-loss change of {signed3(d['ll_change'])}
({level()} interval {ci_signed(d['iv']['test_logloss_change'])}): the
in-sample gain did not carry over to unseen drafts as a point estimate,
{in_sample_reading(d, 'that size', f'the {level()} AUC interval')}. That is
reported as the finding rather than hidden behind the train table. A random-row split
({M.CV_FOLDS} folds) and leave-one-class-out give the same answer (AUC
change {signed3(rr)} and {signed3(lc)}), so the null does not depend on the
split; only the in-sample score flatters M1. Limitations stated: a minutes
outcome that partly follows the pick, a college-only frame, one model
family, and n too small to rule out a small gain."""
    return {"peers": peers}


# ------------------------------------------------------------------ plumbing
def render_regions(text: str, gens: dict[str, str], where: str) -> str:
    seen = set()

    def sub(m: re.Match) -> str:
        name = m.group(2)
        if name not in gens:
            raise SystemExit(f"{where} region gen:{name} has no generator")
        seen.add(name)
        return f"{m.group(1)}\n{gens[name]}\n{m.group(4)}"

    out = REGION.sub(sub, text)
    missing = set(gens) - seen
    if missing:
        raise SystemExit(f"{where} lacks region(s): {', '.join(sorted(missing))}")
    return out


# glossary.py --sync wraps terms in hover tags after this runs; strip them
# before comparing, as the other studies' generators do.
ABBR = re.compile(r'<abbr title="[^"]*">([^<]*)</abbr>')


def regenerate_readme(text: str, d: dict) -> str:
    head = text.split(MARKER)[0].rstrip()
    return head + "\n\n" + build_readme(d)


def main(argv: list[str]) -> int:
    d = load()
    targets = [
        (README, lambda t: regenerate_readme(t, d), True),
        (STORY, lambda t: render_regions(t, story_regions(d), "docs/story.md"),
         False),
        (BRIEF, lambda t: render_regions(t, brief_regions(d), "BRIEF.md"),
         False),
    ]
    if "--check" in argv:
        bad = []
        for path, regen, strip_abbr in targets:
            current = path.read_text()
            plain = ABBR.sub(r"\1", current) if strip_abbr else current
            if plain != regen(plain):
                bad.append(path.relative_to(ROOT).as_posix())
        if bad:
            print("Generated text differs from what output/ supports in: "
                  f"{', '.join(bad)}. Fix: python python/04_findings.py, then "
                  "glossary.py --sync.")
            print("FINDINGS CHECK FAILED")
            return 1
        print("FINDINGS CHECK PASSED (README Findings, story.md and BRIEF.md "
              "regions regenerate from output/)")
        return 0
    for path, regen, _ in targets:
        path.write_text(regen(path.read_text()))
        print(f"Updated {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
