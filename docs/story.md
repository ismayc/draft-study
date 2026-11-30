# College stats add no detectable edge over the pick: a draft model with a negative finding

Every June, analysts publish college-stats models that claim to out-draft
NBA front offices. This study asks the question those models usually skip:
given where a player was actually picked, does his college production tell
you *anything more* about whether he will make it? The draft pick is not a
control variable to brush aside. It **is** the scouting industry's
consensus forecast, assembled from workouts, interviews, medicals, and
thousands of scout-hours. Beating it is the bar.

<!-- gen:tiles -->
<div class="tiles">
<div class="tile"><div class="label">What college stats add</div>
<div class="value">0.000<small> AUC</small></div>
<div class="sub">No detectable gain out of sample: 95% interval -0.025 to +0.026 over the 192 held-out players.</div></div>
<div class="tile"><div class="label">The pick alone</div>
<div class="value">0.829<small> AUC</small></div>
<div class="sub">Out-of-era prediction of rotation outcomes from draft position only (95% interval 0.766 to 0.880).</div></div>
<div class="tile"><div class="label">In-sample flattery</div>
<div class="value">0.844 &rarr; 0.862</div>
<div class="sub">The gain a training-set score reports as skill. Scored on players the model did not see, the estimate falls to 0.000, though its 95% interval still includes a gain this size.</div></div>
<div class="tile"><div class="label">Sample</div>
<div class="value">569</div>
<div class="sub">Drafted college players, 2011&ndash;2022, every historical mismatch in a committed alias table or allowlist.</div></div>
</div>
<!-- /gen:tiles -->

<div class="eyebrow beat">The design</div>

## The model is scored only on drafts it never saw

The design is built to make the answer trustworthy rather than flattering.
569 drafted college players (2011–2022) from Barttorvik's advanced-stats
archive, joined to NBA outcomes by player ID, with the study's one name
join gated at 98% and every historical mismatch in a committed alias table
or allowlist. The outcome is concrete: a real rotation (2,000+ NBA minutes
within three seasons). And the holdout is **by era** (train on the
2011–2018 classes, test on 2019–2022), because that is how a front office
uses a draft model: fit on past classes, applied to the next one. What
matters most is that the model is graded on players it never saw while
fitting; a random-row split, shown below, gives the same answer.

{{svg:dg1_era_holdout|The era holdout. Each dot is one drafted college player in his draft class, blue if he reached a rotation. The model is fit only on the upper block of classes and scored only on the shaded block, which it never sees while fitting, so its score measures how well it ranks drafts it has not seen.}}

**Corrected October 19, 2026.** The name join used to drop college
draftees without a word. An audit found the dropped players; two whose
records were complete are back in the sample, the rest are listed with a
reason, and a gate now fails on any other. Every figure on this page moved
by a few thousandths at most, and the conclusion did not change.

<div class="eyebrow beat">The result</div>

## No detectable gain from the college numbers

The result: a model using only the pick predicts rotation outcomes at
0.829 AUC out of sample. AUC is easiest to read as a count over pairs of
players, drawn below on the held-out classes.

{{svg:dg2_pair_auc|What the test AUC counts. Every held-out player who reached a rotation is paired with every one who did not, and a pair counts as right when the earlier pick is the one who made it. The pick-only model ranks players by pick, so this count reproduces its test AUC exactly, and the scouts' order gets most pairs right.}}

<!-- gen:result -->
Add 15 college box-score features (scoring, rebounding,
usage, stocks, age, height, and more) and the test AUC moves to
0.829, a change of 0.000 (95% interval
-0.025 to +0.026, from resampling the 192 held-out players), and
log-loss is worse by 0.010 (95% interval -0.028 to +0.045). The change is not distinguishable from zero in this data, and a gain larger than the interval's upper end (+0.026 AUC) is not supported by it. In sample the college features
look useful (0.844 → 0.862), but that is a
training-set score: the model is graded on the players it was fit to.
Scored on players the model did not see, the AUC change runs from -0.010 to 0.000 across the 3 out-of-sample designs; only the in-sample score shows a gain (+0.018):

| how the models are scored | pick only | pick + college | change |
|---|---|---|---|
| in sample (fit and scored on train classes) | 0.844 | 0.862 | +0.018 |
| random-row split (fold = PERSON_ID mod 5), all classes | 0.836 | 0.826 | -0.010 |
| leave one draft class out, all classes | 0.837 | 0.832 | -0.005 |
| era holdout (train 2011-2018, test 2019-2022) | 0.829 | 0.829 | 0.000 |
<!-- /gen:result -->

{{svg:dg3_in_sample|The in-sample trap. Scored on the classes it was fit on, the model with college features looks better than the pick alone; scored on the held-out classes, the two land in the same place. The gain on the left is what a training-set score reports as skill. The vertical scale is zoomed to the four values shown, so the gaps look larger than on a scale from zero.}}

<div class="eyebrow beat">The byproduct</div>

## The negative result pays for a pick-value curve

A negative result is only useful if it is stated as one, so this study
promotes it to the headline instead of burying it: public college
production showed no detectable edge over the pick. The byproduct is still
useful, because modeling P(rotation) as a function of the pick gives a
base rate for each draft slot.

{{fig:fig1_pick_curve_py|P(NBA rotation player within three seasons) by draft pick: the study's one essential figure. It turns a negative modeling result into a base rate for each slot: the curve is steep at the top, crosses a coin flip around pick 28, and flattens into the second round. The shaded band is a bootstrap interval for the curve, and the red points are the observed share in each pick band with its interval. Hover any pick for its modeled probability.}}

<!-- gen:curve -->
The observed shares (the points) check the curve's simple form.
For picks 1-3, 29 of 32 players (91%, 95% interval 76% to 97%) reached a rotation, while the curve averages 99.7% there. For picks 51-60 the observed share is 10% (8 of 79) and the curve averages 18%. The fitted curve falls outside the observed 95% interval for picks 1-3 (above). Read the top of the curve as the
observed share, about 91%. The coin-flip pick
is stable: pick 28, with a 95% interval of picks
25 to 31.
<!-- /gen:curve -->

<div class="eyebrow beat">Reading the curve</div>

## Late in the first round, the base rate is near a coin flip

Two readings of the curve do real work in front-office arguments. First,
its steepness at the top says the difference between pick 3 and pick 12 is
large. Consensus is *informative*, which is exactly why beating it is
hard. Second, the coin-flip crossing near the back of the first round says
a typical late first-round pick is about as likely to miss a rotation as to
reach one. The curve gives that average, not the odds for a player a
team's own model rates highly, so a team that trades up late in the first
round needs evidence that its information is private.

<div class="eyebrow beat">The lesson</div>

## An edge likely needs information the consensus does not hold

The result is consistent with a decision-making principle, though it does
not prove it: **an edge likely needs information the consensus does not
already hold** (medicals, workouts, intel, or data nobody else has). A
model built from public box-score inputs and scored on drafts it never saw
shows what those inputs add beyond the pick, which here is no
detectable gain. That is a result about one feature set, one model family,
and one outcome, not a ceiling on all public information, and it is worth
more to a front office than another flattering backtest. The same
discipline as the rest of the family applies (dual R/Python implementation
from the same raw data, point estimates reconciled to floating-point
precision and bootstrap intervals within a stated tolerance, with the era
holdout wired into the gates), because a negative result you cannot trust
is worth nothing at all.

<div class="eyebrow beat">Limits</div>

## What this does not show

<!-- gen:limits -->
- **No detectable gain is not proof of none.** The 95% interval
  for the AUC change runs from -0.025 to +0.026, so a small
  gain inside that range would go undetected with 192 held-out
  players.
- **The outcome favors the pick.** The outcome is minutes, and teams give
  minutes partly because of where a player was drafted (guaranteed
  first-round contracts, development commitments). That part of the outcome
  follows the pick, not college production, so the design tilts toward
  "the pick wins". A quality-based outcome (per-minute impact, second
  contracts) is not tested here.
- **One feature set, one model family.** The result covers
  15 box-score features in an unpenalized logistic
  regression. It is not a ceiling on what public data can add.
- **College players only.** International and G League Ignite paths are
  out of frame.
- **The interval treats the 4 held-out classes as
  fixed.** It resamples players within them; an interval that also
  resampled classes would likely be wider.
- **The curve measures minutes, not trade value.** It is a base rate for a
  typical player at each pick, not the odds for a player a team's own model
  rates highly.
<!-- /gen:limits -->
