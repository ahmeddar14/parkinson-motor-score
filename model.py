import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error

# ---------- Load ----------
x_train = pd.read_csv("X_train_6ZIKlTY.csv").merge(pd.read_csv("y_train_lXj6X5y.csv"), on="Index")
x_test = pd.read_csv("X_test_oiZ2ukx.csv").drop(columns=["time_since_diagnosis"])
x_train["is_test"] = 0
x_test["is_test"] = 1
x_test["target"] = np.nan
df = pd.concat([x_train, x_test], ignore_index=True)

# ---------- Cleaning ----------
df["cohort"] = (df["cohort"] == "B").astype(int)
df["gene"] = df["gene"].map({"No Mutation": 0, "LRRK2+": 1, "GBA+": 2, "OTHER+": 3})
df["age_at_diagnosis"] = df.groupby("patient_id")["age_at_diagnosis"].transform(lambda s: s.fillna(s.mean()))
df["tsd"] = df["age"] - df["age_at_diagnosis"]
df["treated"] = (df["ledd"].notna() | df["time_since_intake_on"].notna()
                 | df["time_since_intake_off"].notna()).astype(int)
df = df.sort_values(["patient_id", "age"]).reset_index(drop=True)

# 5 groups of patients for cross-validation
patients = df["patient_id"].unique()
df["fold"] = df["patient_id"].map(dict(zip(patients, np.random.RandomState(0).randint(0, 5, len(patients)))))

train = (df["is_test"] == 0).values
y = df["target"].values


def predict_oof(columns, params, target=None):
    """Out-of-fold prediction for train, and a model on all of train for test."""
    if target is None:
        target = y
    pred = np.zeros(len(df))
    for k in range(6):
        if k < 5:
            fit_rows = train & (df["fold"].values != k)
            dest = train & (df["fold"].values == k)
        else:
            fit_rows = train
            dest = ~train
        m = HistGradientBoostingRegressor(random_state=0, **params)
        m.fit(df.loc[fit_rows, columns], target[fit_rows])
        pred[dest] = m.predict(df.loc[dest, columns])
    return pred


def rmse_train(col):
    return round(root_mean_squared_error(y[train], df.loc[train, col]), 3)


# ---------- Step 1: per-visit estimate ----------
base = ["cohort", "sexM", "gene", "age_at_diagnosis", "age", "ledd", "time_since_intake_on",
        "time_since_intake_off", "on", "off", "tsd", "treated"]
P1 = {"max_iter": 500, "learning_rate": 0.05}
df["p1"] = predict_oof(base, P1)
df["e1"] = predict_oof(base, P1, target=np.where(train, np.abs(df["p1"] - y), 0))  # expected error
print("RMSE step 1:", rmse_train("p1"))

# ---------- Combined series S: OFF if present, else pseudo-OFF computed from ON ----------
# OFF = target x D and ON = target x D x b: the ON/OFF ratio only depends on the medication (b)
# it is learned on visits where both are measured (train + test, without the target)
both = (df["on"].notna() & df["off"].notna() & (df["off"] > 0)).values
cols_k = ["time_since_intake_on", "time_since_intake_off", "ledd", "tsd", "age", "cohort", "gene", "sexM"]
mk = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
mk.fit(df.loc[both, cols_k], np.log((df["on"] + 0.5) / (df["off"] + 0.5))[both])
df["k"] = mk.predict(df[cols_k])
# patient factor rho (mean of the log residuals, shrunk towards 0)
res_k = np.where(both, np.log((df["on"] + 0.5) / (df["off"] + 0.5)) - df["k"], np.nan)
df["res_k"] = res_k
gk = df.groupby("patient_id")["res_k"]
df["rho"] = gk.transform("sum") / (gk.transform("count") + 2.0)
df["pseudo_off"] = (df["on"] + 0.5) / np.exp(df["k"] + df["rho"]) - 0.5
df["S"] = df["off"].fillna(df["pseudo_off"])
df["S_is_off"] = df["off"].notna().astype(int)
print("ON/OFF ratio: residual sd", np.nanstd(res_k).round(3))

# ---------- Patient features ----------
g = df.groupby("patient_id")
df["vis"] = g.cumcount()
df["nvis"] = g["age"].transform("count")
df["trel"] = df["age"] - g["age"].transform("min")
for c in ["on", "off", "p1", "S"]:
    df[c + "_pm"] = g[c].transform("mean")

# full sequence of the patient: each visit sees all the others
seq = []
for j in range(12):
    visit_j = df[df["vis"] == j].set_index("patient_id")
    df[f"s_p{j}"] = df["patient_id"].map(visit_j["p1"])
    df[f"s_dt{j}"] = df["patient_id"].map(visit_j["age"]) - df["age"]
    seq += [f"s_p{j}", f"s_dt{j}"]
    for c in ["on", "off", "time_since_intake_on", "time_since_intake_off", "ledd", "S", "S_is_off"]:
        df[f"r_{c}{j}"] = df["patient_id"].map(visit_j[c])
        seq.append(f"r_{c}{j}")


# upper envelope: the measured OFF is almost always below the true value
def envelope(a_all, a, v, degree, k):
    a0 = a.mean()
    degree = min(degree, len(a) - 1)
    w = np.ones(len(a))
    for it in range(15):
        c = np.polyfit(a - a0, v, degree, w=w)
        r = v - np.polyval(c, a - a0)
        s = max(np.sqrt(np.mean(r[r > 0] ** 2)) if (r > 0).any() else 1, 1)
        w = np.where(r < -k * s, 0.05, 1.0)
    return np.polyval(c, a_all - a0)


# clean / biased mixture: each OFF is either right (close to the target) or too low
def em_fit(x_all, x, off, prior_mean, pi, s_rel, s_c0, s_c1, s_c2):
    A = np.vander(x, 3, increasing=True)
    mu0 = np.array([prior_mean, 2.7, 0.0])
    P = np.diag([1 / s_c0 ** 2, 1 / s_c1 ** 2, 1 / s_c2 ** 2])
    c = mu0.copy()
    for it in range(30):
        T = np.maximum(A @ c, 1.0)
        sig = s_rel * T + 1.0
        clean = pi * np.exp(-0.5 * ((off - T) / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
        biased = (1 - pi) * (off <= T + sig) / T
        r = clean / (clean + biased + 1e-12)
        W = r / sig ** 2
        c = np.linalg.solve(A.T @ (A * W[:, None]) + P, A.T @ (W * off) + P @ mu0)
    return np.vander(x_all, 3, increasing=True) @ c, r.sum()


em_settings = {"em_a": (0.3, 0.1, 5, 1.0, 0.05), "em_b": (0.4, 0.1, 15, 2.5, 0.2), "em_c": (0.2, 0.12, 5, 1.0, 0.05)}
new = {}
for pid, idx in g.indices.items():
    a = df["age"].values[idx]
    x = a - a.mean()
    for col in ["off", "on", "S"]:
        v = df[col].values[idx]
        m = ~np.isnan(v)
        for degree in [0, 1, 2]:
            for k in [0.5, 1.0]:
                key = f"env_{col}_d{degree}_k{k}"
                new.setdefault(key, np.full(len(df), np.nan))
                if m.sum() > degree:
                    new[key][idx] = envelope(a, a[m], v[m], degree, k)
        for name, f in [("max", np.max), ("q75", lambda z: np.quantile(z, 0.75)), ("q90", lambda z: np.quantile(z, 0.9))]:
            new.setdefault(f"{col}_{name}", np.full(len(df), np.nan))
            if m.any():
                new[f"{col}_{name}"][idx] = f(v[m])
    for series, pre in [("off", ""), ("S", "S")]:
        off = df[series].values[idx]
        m = ~np.isnan(off)
        for name, setting in em_settings.items():
            new.setdefault(pre + name, np.full(len(df), np.nan))
            new.setdefault(pre + name + "_n", np.zeros(len(df)))
            new[pre + name][idx], new[pre + name + "_n"][idx] = em_fit(x, x[m], off[m], df["p1_pm"].values[idx][0], *setting)
for key, v in new.items():
    df[key] = v
for col in ["off", "on", "S"]:
    for w in [3, 5]:
        df[f"{col}_rollmax{w}"] = g[col].transform(lambda s: s.rolling(w, center=True, min_periods=1).max())
        new[f"{col}_rollmax{w}"] = None
print("RMSE EM fit alone:", rmse_train("em_a"))
print("RMSE EM fit on S:", rmse_train("Sem_a"))

# ---------- Step 2: final model ----------
columns = base + ["vis", "nvis", "trel", "e1", "p1", "on_pm", "off_pm", "p1_pm", "S_pm", "rho", "k", "pseudo_off", "S"] + seq + list(new)
P2 = {"max_iter": 1000, "learning_rate": 0.03, "max_leaf_nodes": 63, "min_samples_leaf": 50,
      "l2_regularization": 0.5, "max_features": 0.5}
df["p2"] = predict_oof(columns, P2)
print("RMSE step 2:", rmse_train("p2"))

# ---------- Step 3: final smoothing per patient (parabola) ----------
df["pred"] = 0.0
for pid, idx in df.groupby("patient_id").indices.items():
    a = df["age"].values[idx] - df["age"].values[idx].mean()
    df.loc[idx, "pred"] = np.polyval(np.polyfit(a, df["p2"].values[idx], min(2, len(idx) - 1)), a)
print("Final RMSE (after smoothing):", rmse_train("pred"), "-> MSE:", round(rmse_train("pred") ** 2, 2))

# ---------- Predictions ----------
test = df[~train].sort_values("Index")
predictions = pd.DataFrame({"Index": test["Index"].astype(int), "target": np.clip(test["pred"], 0, 132).round(2)})
predictions.to_csv("predictions.csv", index=False, lineterminator="\n")
print("Wrote predictions.csv:", predictions.shape)
