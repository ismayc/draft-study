# Draft model: the same findings for three audiences

## For the front office

We asked whether a drafted player's college box-score numbers tell you
anything his draft slot doesn't. On twelve draft classes, for this outcome,
we found no detectable gain: on drafts neither model saw, a model that
knows only where a player was picked predicts "rotation player within three
years" about as well as one that also reads his college stat line. The data
cannot rule out a small gain, and the outcome (minutes) partly follows the
pick itself, which favors the pick. Two practical reads: first, the curve
by pick (very likely near the top, about a coin flip by the late first) is
a base rate for pick valuations, measured in minutes rather than trade
value; second, if a draft model is going to beat the board, it likely needs
inputs the board hasn't seen (tracking data, medical, intel), not another
pass over the box score.

## For analytics peers

n=569 drafted college players, classes 2011-2022 (Torvik advanced stats;
outcome ≥2,000 NBA minutes in three seasons via DraftHistory PERSON_ID join
to LeagueDash totals: the only name matching is Torvik↔DraftHistory, gated
at 98%+ with a committed alias table and an allowlist, `python/05_join_gate.py`). Logistic M0 (log pick) vs M1
(+15 college features), same hand-rolled IRLS as the shot-quality study,
independently implemented in R and Python from the same raw data, with
point estimates reconciling to floating-point precision and bootstrap
interval endpoints within a stated tolerance.

<!-- gen:peers -->
Era holdout (train 2011-2018, test 2019-2022): M1
gains +0.018 AUC in-sample and 0.000 out-of-sample
(95% interval -0.025 to +0.026, player bootstrap of the 192
test players) with a log-loss change of +0.010
(95% interval -0.028 to +0.045): the
in-sample gain did not carry over to unseen drafts as a point estimate,
though the 95% AUC interval still includes a gain that size. That is
reported as the finding rather than hidden behind the train table. A random-row split
(5 folds) and leave-one-class-out give the same answer (AUC
change -0.010 and -0.005), so the null does not depend on the
split; only the in-sample score flatters M1. Limitations stated: a minutes
outcome that partly follows the pick, a college-only frame, one model
family, and n too small to rule out a small gain.
<!-- /gen:peers -->

## For the executive summary (three bullets)

- Tested whether public college stats add draft insight beyond the pick
  itself, on twelve draft classes with a held-out four-class test.
- No detectable gain: on drafts the model never saw, the college stats did
  not improve on the pick. The estimated gain fell to about zero, though the
  uncertainty around it still includes a gain the size of the in-sample
  one. A small gain cannot be ruled out, and the minutes outcome favors the
  pick.
- Byproduct: a probability-by-pick curve (very likely near the top, a coin
  flip by the late first) as a base rate for valuing picks. Its simple form
  is checked against the observed share by pick band, published next to
  it, and it measures minutes, not trade value.
