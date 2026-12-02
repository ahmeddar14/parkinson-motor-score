# Predicting the motor score of Parkinson's patients

For each visit of a patient with Parkinson's disease, the goal is to predict their **true
motor score without medication** (0–132 scale). The inputs are the ON / OFF measurements,
which are noisy and often missing, the treatment (LEDD dose, time since the last intake),
genetics (LRRK2, GBA…), age and time since diagnosis. The benchmark comes from
[ChallengeData](https://challengedata.ens.fr). About 55,000 visits for training and
23,000 for testing, with different patients in the two sets.

**Result: MSE of 7.55 in cross-validation grouped by patient** (RMSE 2.75), down from
10.12 for the previous version (8.99 on the public leaderboard).

## What the data analysis shows

Before modelling, I studied the structure of the noise. This is where most of the gain
came from:

- The target is a **smooth curve per patient**: a patient-specific level plus a slope of
  about 2.5 points per year. A degree 2 to 3 polynomial per patient describes it almost
  exactly.
- **OFF = target × D**: D is a "day" factor, independent from one visit to the next, with
  a median of 0.84. It cannot be predicted and its spread grows like target^0.6. So the
  measured OFF is almost always *below* the true value.
- **ON = target × D × b**: b is the effect of the medication. It depends on the time since
  the intake and on a patient-specific factor.

Consequence: the ON/OFF ratio only depends on the treatment. It can be learned on the
visits where both are measured, which makes it possible to rebuild a **pseudo-OFF** when
only ON is measured.

## Model

All intermediate predictions are made out-of-fold (5 folds grouped by patient) to avoid
leaks.

1. **Per-visit estimate**: gradient boosting (`HistGradientBoostingRegressor`) on the raw
   features, plus a second model that predicts the expected error.
2. **Combined series S**: measured OFF when available, otherwise pseudo-OFF = ON /
   (predicted ON/OFF ratio × patient factor ρ). ρ is the mean of the residuals, shrunk
   towards 0.
3. **Patient-level features**:
   - the full sequence of the patient's visits (each visit sees all the others);
   - **upper envelope**: an iterative polynomial fit that ignores points far below,
     since the noise always pulls down;
   - **EM mixture**: each OFF is either "clean" (close to the target) or biased low, with
     a Bayesian prior on the trajectory;
   - rolling maxima, high quantiles.
4. **Final model**: gradient boosting on all these features.
5. **Smoothing**: a parabola per patient on the predictions, since the target is smooth.

## History

The git history follows the successive versions:

| Version | Main idea | CV MSE |
|---|---|---|
| v1 | Basic features, RF / AdaBoost / boosting compared, CV grouped by patient | — |
| v2 | Two steps: per-visit estimate then smoothing over the patient, hyper-parameter search | — |
| v3 | Patient sequence, upper envelope, EM fit, final parabolic smoothing | 10.12 |
| v4 | Pseudo-OFF rebuilt from ON, used everywhere OFF was used | **7.55** |

Ideas tried without gain: pure likelihood per patient (RMSE ≈ 5), a second stacking pass
(MSE 8.19).

## Run

The data cannot be shared: it can be downloaded from ChallengeData after signing up. Put
`X_train_6ZIKlTY.csv`, `y_train_lXj6X5y.csv` and `X_test_oiZ2ukx.csv` in this folder, then:

```bash
pip install -r requirements.txt
python model.py     # prints the CV score of each step and writes predictions.csv
```
