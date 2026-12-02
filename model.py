import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import root_mean_squared_error

# ---------- Load ----------
x_train = pd.read_csv("X_train_6ZIKlTY.csv")
y_train = pd.read_csv("y_train_lXj6X5y.csv")
x_test = pd.read_csv("X_test_oiZ2ukx.csv")


# ---------- Features ----------
def prepare(df):
    df = df.copy()
    df["time_since_diagnosis"] = df["age"] - df["age_at_diagnosis"]

    # categorical variables -> numbers
    df["cohort"] = (df["cohort"] == "B").astype(int)
    df["gene"] = df["gene"].map({"No Mutation": 0, "LRRK2+": 1, "GBA+": 2, "OTHER+": 3})
    df["gene"] = df["gene"].fillna(-1)

    # visits of each patient in time order
    df = df.sort_values(["patient_id", "age"])
    g = df.groupby("patient_id")

    df["visit_num"] = g.cumcount()
    df["n_visits"] = g["age"].transform("count")
    df["age_first_visit"] = g["age"].transform("min")
    df["time_since_first_visit"] = df["age"] - df["age_first_visit"]

    # patient statistics over all visits
    for col in ["on", "off", "ledd"]:
        df[col + "_patient_mean"] = g[col].transform("mean")
        df[col + "_patient_max"] = g[col].transform("max")
        df[col + "_patient_min"] = g[col].transform("min")

    # OFF / ON score of the previous and next visit
    for col in ["on", "off"]:
        df[col + "_prev"] = g[col].transform(lambda s: s.ffill().shift(1))
        df[col + "_next"] = g[col].transform(lambda s: s.bfill().shift(-1))

    # linear interpolation of OFF over time for each patient
    def interpolate(sub_df):
        known = sub_df["off"].notna()
        if known.sum() == 0:
            return pd.Series(np.nan, index=sub_df.index)
        return pd.Series(np.interp(sub_df["age"], sub_df.loc[known, "age"], sub_df.loc[known, "off"]),
                         index=sub_df.index)

    df["off_interp"] = g[["age", "off"]].apply(interpolate).reset_index(level=0, drop=True)

    # slope of OFF over time (disease progression)
    def slope(sub_df):
        known = sub_df["off"].notna()
        if known.sum() < 2:
            return np.nan
        return np.polyfit(sub_df.loc[known, "age"], sub_df.loc[known, "off"], 1)[0]

    slopes = g[["age", "off"]].apply(slope)
    df["off_slope"] = df["patient_id"].map(slopes)

    # OFF / ON ratio
    df["ratio_off_on"] = df["off_patient_mean"] / (df["on_patient_mean"] + 1)

    df = df.sort_values("Index")
    return df


train = prepare(x_train)
test = prepare(x_test)
y = y_train.set_index("Index").loc[train["Index"], "target"].values

columns = [c for c in train.columns if c not in ["Index", "patient_id"]]
X = train[columns]
X_t = test[columns]
groups = train["patient_id"]

print("Number of features:", len(columns))


# ---------- Cross-validation grouped by patient ----------
def evaluate(name, model, X_cv):
    gkf = GroupKFold(n_splits=5)
    scores = []
    for idx_tr, idx_val in gkf.split(X_cv, y, groups):
        model.fit(X_cv.iloc[idx_tr], y[idx_tr])
        pred = model.predict(X_cv.iloc[idx_val])
        scores.append(root_mean_squared_error(y[idx_val], pred))
    print(f"{name:25s} RMSE = {np.mean(scores):.3f} (+/- {np.std(scores):.3f})")
    return np.mean(scores)


# RandomForest and AdaBoost do not handle NaN -> replace with -1
X_filled = X.fillna(-1)
X_t_filled = X_t.fillna(-1)

rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=0)
ada = AdaBoostRegressor(DecisionTreeRegressor(max_depth=8), n_estimators=100, learning_rate=0.05, random_state=0)
hgb = HistGradientBoostingRegressor(max_iter=800, learning_rate=0.05, max_leaf_nodes=63,
                                    min_samples_leaf=20, l2_regularization=1.0, random_state=0)

results = {}
results["RandomForest"] = evaluate("RandomForest", rf, X_filled)
results["AdaBoost"] = evaluate("AdaBoost", ada, X_filled)
results["GradientBoosting (HGB)"] = evaluate("GradientBoosting (HGB)", hgb, X)

# ---------- Final training + predictions ----------
best = min(results, key=results.get)
print("Best model:", best)

if best == "RandomForest":
    rf.fit(X_filled, y)
    pred_test = rf.predict(X_t_filled)
elif best == "AdaBoost":
    ada.fit(X_filled, y)
    pred_test = ada.predict(X_t_filled)
else:
    hgb.fit(X, y)
    pred_test = hgb.predict(X_t)

predictions = pd.DataFrame({"Index": test["Index"], "target": pred_test})
predictions.to_csv("predictions.csv", index=False)
print("Wrote predictions.csv:", predictions.shape)
