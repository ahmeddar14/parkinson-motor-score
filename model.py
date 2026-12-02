import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import root_mean_squared_error

# ---------- Load ----------
x_train = pd.read_csv("X_train_6ZIKlTY.csv")
y_train = pd.read_csv("y_train_lXj6X5y.csv")
x_test = pd.read_csv("X_test_oiZ2ukx.csv").drop(columns=["time_since_diagnosis"])

x_train = x_train.merge(y_train, on="Index")
x_test["target"] = np.nan

# train and test are processed together for the per-visit features
x_train["is_test"] = 0
x_test["is_test"] = 1
df = pd.concat([x_train, x_test], ignore_index=True)


# ---------- 1. Cleaning ----------
def clean(df):
    df = df.copy()
    df["cohort"] = (df["cohort"] == "B").astype(int)
    df["gene_known"] = df["gene"].notna().astype(int)
    df["gene"] = df["gene"].map({"No Mutation": 0, "LRRK2+": 1, "GBA+": 2, "OTHER+": 3})

    # missing age at diagnosis: use the patient's value if it exists in another visit
    df["age_at_diagnosis"] = df.groupby("patient_id")["age_at_diagnosis"].transform(lambda s: s.fillna(s.mean()))
    df["time_since_diagnosis"] = df["age"] - df["age_at_diagnosis"]

    # untreated patient = no dose and no intake time
    df["treated"] = (df["ledd"].notna() | df["time_since_intake_on"].notna()
                     | df["time_since_intake_off"].notna()).astype(int)
    df["has_off"] = df["off"].notna().astype(int)
    df["has_on"] = df["on"].notna().astype(int)

    df = df.sort_values(["patient_id", "age"]).reset_index(drop=True)
    df["visit_num"] = df.groupby("patient_id").cumcount()
    df["time_since_first_visit"] = df["age"] - df.groupby("patient_id")["age"].transform("min")
    return df


df = clean(df)

# ---------- 2. Quick analysis ----------
tr = df[df["is_test"] == 0]
print("Mean target - OFF (untreated):", round((tr["target"] - tr["off"])[tr["treated"] == 0].mean(), 2))
print("Mean target - OFF (treated)  :", round((tr["target"] - tr["off"])[tr["treated"] == 1].mean(), 2))
print("Mean target - ON             :", round((tr["target"] - tr["on"]).mean(), 2))

# split patients into 5 folds (the same split everywhere to avoid leaks)
patients = df["patient_id"].unique()
rng = np.random.RandomState(0)
fold_of = dict(zip(patients, rng.randint(0, 5, len(patients))))
df["fold"] = df["patient_id"].map(fold_of)


# ---------- 3. Step 1: per-visit estimate ----------
visit_cols = ["cohort", "sexM", "gene", "gene_known", "age_at_diagnosis", "age", "ledd",
              "time_since_intake_on", "time_since_intake_off", "on", "off",
              "time_since_diagnosis", "treated", "has_off", "has_on"]


def step1(df):
    """Out-of-fold prediction for train, and a model on all of train for test."""
    pred = np.zeros(len(df))
    train = df["is_test"] == 0
    for k in range(5):
        fit_rows = train & (df["fold"] != k)
        val = train & (df["fold"] == k)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0)
        m.fit(df.loc[fit_rows, visit_cols], df.loc[fit_rows, "target"])
        pred[val.values] = m.predict(df.loc[val, visit_cols])
    m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=0)
    m.fit(df.loc[train, visit_cols], df.loc[train, "target"])
    test = df["is_test"] == 1
    pred[test.values] = m.predict(df.loc[test, visit_cols])
    return pred


df["p1"] = step1(df)
tr = df[df["is_test"] == 0]
print("RMSE step 1 (single visit):", round(root_mean_squared_error(tr["target"], tr["p1"]), 3))


# ---------- 4. Smooth step 1 over all visits of the patient ----------
def smooth_patient(age, p, degree):
    """Fit a polynomial of p against age (lower degree if few visits)."""
    n = len(age)
    degree = min(degree, n - 1)
    if degree <= 0:
        return np.full(n, p.mean())
    a = age - age.mean()
    coef = np.polyfit(a, p, degree)
    return np.polyval(coef, a)


def add_smoothing(df):
    df = df.copy()
    for degree in [1, 2]:
        df[f"p1_smooth{degree}"] = np.nan
    df["p1_slope"] = np.nan
    for pid, idx in df.groupby("patient_id").groups.items():
        age = df.loc[idx, "age"].values
        p = df.loc[idx, "p1"].values
        df.loc[idx, "p1_smooth1"] = smooth_patient(age, p, 1)
        df.loc[idx, "p1_smooth2"] = smooth_patient(age, p, 2)
        if len(idx) >= 2:
            df.loc[idx, "p1_slope"] = np.polyfit(age, p, 1)[0]
    g = df.groupby("patient_id")
    df["n_visits"] = g["age"].transform("count")
    df["p1_patient_mean"] = g["p1"].transform("mean")
    df["p1_prev"] = g["p1"].shift(1)
    df["p1_next"] = g["p1"].shift(-1)
    df["p1_rolling_mean"] = g["p1"].transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
    for col in ["on", "off", "ledd"]:
        df[col + "_patient_mean"] = g[col].transform("mean")
    df["off_interp"] = g[["age", "off"]].apply(
        lambda s: pd.Series(np.interp(s["age"], s["age"][s["off"].notna()], s["off"][s["off"].notna()])
                            if s["off"].notna().any() else np.nan, index=s.index)
    ).reset_index(level=0, drop=True)
    df["frac_off"] = g["has_off"].transform("mean")
    return df


df = add_smoothing(df)
tr = df[df["is_test"] == 0]
print("RMSE smoothing degree 1   :", round(root_mean_squared_error(tr["target"], tr["p1_smooth1"]), 3))
print("RMSE smoothing degree 2   :", round(root_mean_squared_error(tr["target"], tr["p1_smooth2"]), 3))

# ---------- 5. Step 2: final model ----------
final_cols = visit_cols + ["visit_num", "time_since_first_visit", "n_visits", "p1", "p1_smooth1",
                           "p1_smooth2", "p1_slope", "p1_patient_mean", "p1_prev", "p1_next",
                           "p1_rolling_mean", "on_patient_mean", "off_patient_mean", "ledd_patient_mean",
                           "off_interp", "frac_off"]

train = df[df["is_test"] == 0].reset_index(drop=True)
test = df[df["is_test"] == 1].reset_index(drop=True)
X = train[final_cols]
y = train["target"].values


def cv_score(params, n_folds=5):
    scores = []
    for k in range(n_folds):
        fit_rows = train["fold"] != k
        val = train["fold"] == k
        m = HistGradientBoostingRegressor(random_state=0, **params)
        m.fit(X[fit_rows], y[fit_rows])
        scores.append(root_mean_squared_error(y[val], m.predict(X[val])))
    return np.mean(scores)


base_params = {"max_iter": 600, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 20}
print("RMSE step 2 (base params) :", round(cv_score(base_params), 3))

rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=0)
sc = []
for k in range(5):
    fit_rows, val = train["fold"] != k, train["fold"] == k
    rf.fit(X[fit_rows].fillna(-1), y[fit_rows])
    sc.append(root_mean_squared_error(y[val], rf.predict(X[val].fillna(-1))))
print("RMSE step 2 RandomForest  :", round(np.mean(sc), 3))

# ---------- 6. Hyper-parameter search (random search) ----------
grid = {
    "learning_rate": [0.02, 0.03, 0.05, 0.08],
    "max_iter": [400, 800, 1200],
    "max_leaf_nodes": [15, 31, 63, 127],
    "min_samples_leaf": [10, 20, 50, 100],
    "l2_regularization": [0.0, 0.5, 1.0, 5.0],
    "max_features": [0.5, 0.8, 1.0],
}
rng = np.random.RandomState(1)
best_score, best_params = cv_score(base_params), base_params
for trial in range(25):
    params = {key: values[rng.randint(len(values))] for key, values in grid.items()}
    s = cv_score(params)
    print(f"trial {trial:2d}  RMSE = {s:.4f}  {params}")
    if s < best_score:
        best_score, best_params = s, params

print("\nBest params :", best_params)
print("Best CV RMSE:", round(best_score, 4))

# ---------- 7. Final training (average of 5 seeds) + predictions ----------
pred_test = np.zeros(len(test))
for seed in range(5):
    m = HistGradientBoostingRegressor(random_state=seed, **best_params)
    m.fit(X, y)
    pred_test += m.predict(test[final_cols]) / 5
pred_test = np.clip(pred_test, 0, 132)

predictions = pd.DataFrame({"Index": test["Index"].astype(int), "target": pred_test}).sort_values("Index")
predictions["target"] = predictions["target"].round(2)
predictions.to_csv("predictions.csv", index=False, sep=",", lineterminator="\n", encoding="utf-8")
print("Wrote predictions.csv:", predictions.shape)
