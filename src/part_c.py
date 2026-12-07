"""Part C -- segments, spend model and revenue at risk.

Reads data/clean/subscribers.csv (Part A) and outputs/test_scores.csv (Part B).
Writes outputs/segments.csv and outputs/retention_priority.csv."""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import CLEAN, OUT, header, save_metrics
from features import SPEND_FEATURES, SPEND_TARGET

CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
FINAL_K = 4
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
VIEWING = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]


def name_segments(profile):
    """Give each cluster a business name: Premium = highest mean recharge, At-Risk = highest churn, rest by spend."""
    names, actions = {}, {}
    prem = profile["monthly_recharge_inr"].idxmax()
    risk = profile["churn_rate"].idxmax()
    names[prem], actions[prem] = "Premium Bingers", "Protect with priority service, early HD/sports upgrades and loyalty perks."
    names[risk], actions[risk] = "New Joiners At-Risk", "Onboarding calls, auto-renew setup and early-tenure retention offers."
    rest = profile.drop(index=[prem, risk]).sort_values("monthly_recharge_inr")
    labels = [("Budget Light Viewers", "Keep cost low: value packs, cheaper-plan nudges instead of losing them."),
              ("Established Family Viewers", "Cross-sell add-on packs and HD upgrades; low-touch retention.")]
    for cid, (n, a) in zip(rest.index, labels):
        names[cid], actions[cid] = n, a
    return names, actions


def main():
    m = {}
    subs = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))

    header("Part C task 1 -- K-means, K = 2..8")
    scaler = StandardScaler().fit(subs[CLUSTER_COLS])
    Z = scaler.transform(subs[CLUSTER_COLS])
    table = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        table.append({"K": k, "inertia": round(float(km.inertia_), 1), "silhouette": round(float(silhouette_score(Z, km.labels_)), 3)})
    m["kmeans_table"] = table
    print(pd.DataFrame(table).to_string(index=False))

    header(f"Part C task 2 -- profile K={FINAL_K}, name, assign")
    km = KMeans(n_clusters=FINAL_K, n_init=10, random_state=42).fit(Z)
    subs["segment_id"] = km.labels_
    prof = subs.groupby("segment_id").agg(size=("subscriber_id", "size"), tenure_months=("tenure_months", "mean"),
                                          hours_watched_per_week=("hours_watched_per_week", "mean"),
                                          monthly_recharge_inr=("monthly_recharge_inr", "mean"), churn_rate=("churned", "mean"))
    names, actions = name_segments(prof)
    prof["segment_name"] = prof.index.map(names)
    prof["action"] = prof.index.map(actions)
    prof["flag"] = ""
    prof.loc[prof["monthly_recharge_inr"].idxmax(), "flag"] = "Premium"
    prof.loc[prof["churn_rate"].idxmax(), "flag"] = "At-Risk"
    print(prof.round(3).to_string())
    m["profile"] = prof.round(3).reset_index().to_dict("records")

    new = pd.DataFrame([{"tenure_months": 4, "hours_watched_per_week": 15, "monthly_recharge_inr": 520}])
    z_new = scaler.transform(new[CLUSTER_COLS])[0]
    dists = np.sqrt(((km.cluster_centers_ - z_new) ** 2).sum(axis=1))          # Euclidean distance by hand
    nearest = int(np.argmin(dists))
    pred = int(km.predict(scaler.transform(new[CLUSTER_COLS]))[0])
    assert nearest == pred
    m["new_subscriber"] = {"scaled": [round(float(v), 3) for v in z_new],
                           "distances": {f"{i} ({names[i]})": round(float(d), 3) for i, d in enumerate(dists)},
                           "nearest_by_hand": nearest, "nearest_name": names[nearest], "kmeans_predict": pred, "agree": nearest == pred}
    print("new subscriber:", m["new_subscriber"])
    subs["segment_name"] = subs["segment_id"].map(names)
    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(os.path.join(OUT, "segments.csv"), index=False)
    print("wrote outputs/segments.csv", len(subs))

    header("Part C task 3a -- correlation of viewing features")
    corr = subs[VIEWING].corr()
    print(corr.round(3).to_string())
    pairs = [{"pair": f"{a} - {b}", "r": round(float(corr.loc[a, b]), 3)}
             for i, a in enumerate(VIEWING) for b in VIEWING[i + 1:]]
    m["correlation_matrix"] = corr.round(3).to_dict()
    m["corr_pairs"] = sorted(pairs, key=lambda p: -abs(p["r"]))
    m["corr_pairs_above_0.9"] = [p for p in m["corr_pairs"] if abs(p["r"]) > 0.9]
    print("pairs |r| > 0.9:", m["corr_pairs_above_0.9"])

    header("Part C task 3b -- spend model (non-churners only)")
    stay = subs[subs["churned"] == 0]
    X, y = stay[SPEND_FEATURES], stay[SPEND_TARGET]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    m["spend_split"] = {"train": len(Xtr), "test": len(Xte)}
    print(m["spend_split"])
    models = {}
    lin = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(Xtr, ytr)
    models["LinearRegression"] = (lin, None, float(cross_val_score(lin, Xtr, ytr, cv=5, scoring="r2").mean()))
    for name, est in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
        gs = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", est)]), {"model__alpha": ALPHAS},
                          cv=5, scoring="r2").fit(Xtr, ytr)
        models[name] = (gs.best_estimator_, gs.best_params_["model__alpha"], float(gs.best_score_))
    res = []
    for name, (p, alpha, cvr2) in models.items():
        pr = p.predict(Xte)
        res.append({"model": name, "best_alpha": alpha, "cv_r2": round(cvr2, 4), "test_r2": round(r2_score(yte, pr), 4),
                    "test_mae": round(mean_absolute_error(yte, pr), 2), "test_rmse": round(float(np.sqrt(mean_squared_error(yte, pr))), 2)})
    m["spend_models"] = res
    print(pd.DataFrame(res).to_string(index=False))
    coef_tab = pd.DataFrame({n: models[n][0].named_steps["model"].coef_ for n in models}, index=SPEND_FEATURES)
    m["spend_coefficients"] = coef_tab.round(3).to_dict()
    print(coef_tab.round(3).to_string())

    header("Part C task 3c -- Lasso zero coefficients")
    lasso_coef = pd.Series(models["Lasso"][0].named_steps["model"].coef_, index=SPEND_FEATURES)
    m["lasso_zero"] = lasso_coef[lasso_coef == 0].index.tolist()
    print("exactly zero:", m["lasso_zero"])

    header("Part C task 3d -- coefficient stability over five 80% subsamples")
    idx = SPEND_FEATURES.index("hours_watched_per_week")
    co = {"LinearRegression": [], "Ridge(alpha=30)": []}
    for k in range(5):
        Xs = Xtr.sample(frac=0.8, random_state=k)
        ys = ytr.loc[Xs.index]
        co["LinearRegression"].append(Pipeline([("s", StandardScaler()), ("m", LinearRegression())]).fit(Xs, ys).named_steps["m"].coef_[idx])
        co["Ridge(alpha=30)"].append(Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=30))]).fit(Xs, ys).named_steps["m"].coef_[idx])
    m["stability"] = {n: {"coefs": [round(float(c), 3) for c in v], "std_ddof0": round(float(np.std(v)), 3),
                          "std_ddof1": round(float(np.std(v, ddof=1)), 3)} for n, v in co.items()}
    print(m["stability"])

    header("Part C task 4 -- revenue at risk on the 480 Part B test subscribers")
    scores = pd.read_csv(os.path.join(OUT, "test_scores.csv"))
    t = scores.merge(subs[["subscriber_id", "segment_name"] + SPEND_FEATURES], on="subscriber_id", how="left")
    assert len(t) == 480
    ridge = models["Ridge"][0]
    t["predicted_next_recharge_inr"] = ridge.predict(t[SPEND_FEATURES])
    t["revenue_at_risk_inr"] = t["churn_probability"] * t["predicted_next_recharge_inr"]
    top = t.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    cols = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr", "segment_name", "churned"]
    top[cols].to_csv(os.path.join(OUT, "retention_priority.csv"), index=False)
    m["priority"] = {"sum_revenue_at_risk": round(float(top["revenue_at_risk_inr"].sum()), 2),
                     "n_churned": int(top["churned"].sum()), "rows": top[cols].round(4).to_dict("records")}
    print(top[cols].round(3).to_string(index=False))
    print(f"sum of revenue at risk INR {m['priority']['sum_revenue_at_risk']:,}; churned {m['priority']['n_churned']} of 15")
    save_metrics("part_c", m)


if __name__ == "__main__":
    main()
