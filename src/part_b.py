"""Part B -- churn prediction you can trust.

Order in which the data sets are used:
  1. train (1,440 rows): fit every imputer/scaler/encoder and every model; GridSearchCV folds come only from here.
  2. validation (480 rows): compare models, depth sweep, leakage experiment, choose the cost-optimal threshold, choose the model.
  3. test (480 rows): used once at the end with the thresholds already fixed; never used for any choice.
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import CLEAN, OUT, header, save_metrics
from features import CATEGORICAL, CHURN_FEATURES, LEAKAGE, NUMERIC, TARGET, build_feature_table

COST_FN, COST_FP = 1200, 300                  # missed churner, needless offer (INR)
THRESHOLDS = np.round(np.arange(0.10, 0.9001, 0.05), 2)


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    """ColumnTransformer: median-impute + scale numerics, mode-impute + one-hot categoricals."""
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, list(numeric)), ("cat", cat, list(categorical))])


def make_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):
    """Preprocessor + estimator in one Pipeline, so preprocessing is always fitted on training rows only."""
    return Pipeline([("prep", make_preprocessor(numeric, categorical)), ("clf", model)])


def clf_metrics(y, pred):
    """Accuracy, precision, recall and F1 of the churn class."""
    return {"accuracy": round(accuracy_score(y, pred), 3), "precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred), 3), "f1": round(f1_score(y, pred), 3)}


def cost(y, pred):
    """Business cost: 1,200 per missed churner + 300 per needless retention offer."""
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return int(COST_FN * fn + COST_FP * fp)


def load_data():
    """Read the Part A clean tables and build the modelling table."""
    subs = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN, "recharges.csv"))
    return build_feature_table(subs, rech)


def main():
    m = {}
    df = load_data()
    header("Part B task 1 -- framing and class balance")
    m["class_balance"] = {"churned": int(df[TARGET].sum()), "n": len(df), "pct": round(100 * df[TARGET].mean(), 2)}
    print(m["class_balance"])

    header("Part B task 2 -- modelling table, split, leakage")
    m["recency_missing"] = int(df["recency_days"].isna().sum())
    print(f"recency_days missing for {m['recency_missing']} subscribers; {len(NUMERIC)} numeric + {len(CATEGORICAL)} categorical features")
    y = df[TARGET]
    rest, test = train_test_split(df, test_size=0.2, stratify=y, random_state=42)
    train, val = train_test_split(rest, test_size=0.25, stratify=rest[TARGET], random_state=42)
    m["split"] = {k: {"rows": len(d), "churners": int(d[TARGET].sum())} for k, d in
                  [("train", train), ("validation", val), ("test", test)]}
    print(m["split"])
    Xtr, ytr, Xva, yva, Xte, yte = train[CHURN_FEATURES], train[TARGET], val[CHURN_FEATURES], val[TARGET], test[CHURN_FEATURES], test[TARGET]

    # leakage experiment: next_cycle_recharge_inr as numeric (blanks left missing), closure_request_logged as categorical
    leak_num, leak_cat = NUMERIC + ["next_cycle_recharge_inr"], CATEGORICAL + ["closure_request_logged"]
    res = {}
    for name, (nc, cc) in {"with_leakage": (leak_num, leak_cat), "without_leakage": (NUMERIC, CATEGORICAL)}.items():
        p = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42), nc, cc).fit(train[nc + cc], ytr)
        pred = p.predict(val[nc + cc])
        res[name] = {"accuracy": round(accuracy_score(yva, pred), 3), "f1": round(f1_score(yva, pred), 3)}
    m["leakage"] = res
    print("leakage experiment (validation):", res)

    header("Part B task 3 -- preprocessing fitted on train only")
    prep = make_preprocessor().fit(Xtr)
    Zt = prep.transform(Xtr)
    Zt = Zt.toarray() if hasattr(Zt, "toarray") else Zt
    num_steps = prep.named_transformers_["num"].named_steps
    m["preprocess"] = {"n_output_columns": int(Zt.shape[1]),
                       "learned_median_age": float(num_steps["imputer"].statistics_[NUMERIC.index("age")]),
                       "scaler_mean_tenure_train": round(float(num_steps["scaler"].mean_[NUMERIC.index("tenure_months")]), 2),
                       "full_data_mean_tenure": round(float(df["tenure_months"].mean()), 2),
                       "missing_after_transform": int(np.isnan(Zt).sum())}
    for part in (Xva, Xte):
        z = prep.transform(part)
        assert not np.isnan(z.toarray() if hasattr(z, "toarray") else z).any()
    assert m["preprocess"]["missing_after_transform"] == 0
    print(m["preprocess"])

    header("Part B task 4 -- baseline, simple models, overfitting")
    base = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).predict(Xva)
    m["baseline"] = {"accuracy": round(accuracy_score(yva, base), 3), "f1": round(f1_score(yva, base, zero_division=0), 3)}
    lr = make_pipeline(LogisticRegression(max_iter=1000)).fit(Xtr, ytr)
    m["logreg_default"] = clf_metrics(yva, lr.predict(Xva))
    dt = make_pipeline(DecisionTreeClassifier(random_state=42)).fit(Xtr, ytr)
    rf = make_pipeline(RandomForestClassifier(n_estimators=100, random_state=42)).fit(Xtr, ytr)
    m["tree_default"] = {"train_accuracy": round(accuracy_score(ytr, dt.predict(Xtr)), 3), "val_f1": round(f1_score(yva, dt.predict(Xva)), 3)}
    m["forest_default"] = {"train_accuracy": round(accuracy_score(ytr, rf.predict(Xtr)), 3), "val_f1": round(f1_score(yva, rf.predict(Xva)), 3)}
    sweep = []
    for d in range(1, 11):
        t = make_pipeline(DecisionTreeClassifier(max_depth=d, random_state=42)).fit(Xtr, ytr)
        sweep.append({"max_depth": d, "train_accuracy": round(accuracy_score(ytr, t.predict(Xtr)), 3),
                      "val_f1": round(f1_score(yva, t.predict(Xva)), 3)})
    m["depth_sweep"] = sweep
    for k in ("baseline", "logreg_default", "tree_default", "forest_default"):
        print(k, m[k])
    print(pd.DataFrame(sweep).to_string(index=False))

    header("Part B task 5 -- GridSearchCV with StratifiedKFold")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs_lr = GridSearchCV(make_pipeline(LogisticRegression(max_iter=1000)), {"clf__C": [0.01, 0.1, 1, 10, 100]},
                         cv=cv, scoring="f1").fit(Xtr, ytr)
    rf_grid = {"clf__n_estimators": [50, 100, 150], "clf__max_depth": [3, 4, 5, 6, 8], "clf__max_features": [3, 4, 5]}
    gs_rf = GridSearchCV(make_pipeline(RandomForestClassifier(random_state=42)), rf_grid, cv=cv, scoring="f1").fit(Xtr, ytr)
    n_comb = len(gs_rf.cv_results_["params"])
    m["grid"] = {
        "logreg": {"best_params": gs_lr.best_params_, "cv_f1_mean": round(gs_lr.best_score_, 3),
                   "cv_f1_std": round(float(gs_lr.cv_results_["std_test_score"][gs_lr.best_index_]), 3),
                   "all_C": {str(p["clf__C"]): round(s, 3) for p, s in zip(gs_lr.cv_results_["params"], gs_lr.cv_results_["mean_test_score"])}},
        "forest": {"best_params": gs_rf.best_params_, "cv_f1_mean": round(gs_rf.best_score_, 3),
                   "cv_f1_std": round(float(gs_rf.cv_results_["std_test_score"][gs_rf.best_index_]), 3),
                   "n_combinations": n_comb, "n_fits": n_comb * cv.get_n_splits()},
    }
    print(m["grid"])

    header("Part B task 6 -- cost-based threshold on validation, then test once")
    models = {"random_forest": gs_rf.best_estimator_, "logistic_regression": gs_lr.best_estimator_}
    m["thresholds"], chosen = {}, {}
    for name, model in models.items():
        p = model.predict_proba(Xva)[:, 1]
        curve = [{"threshold": float(t), "cost": cost(yva, (p >= t).astype(int))} for t in THRESHOLDS]
        best = min(curve, key=lambda r: r["cost"])        # first (lowest) threshold wins ties
        chosen[name] = best["threshold"]
        m["thresholds"][name] = {"best_threshold": best["threshold"], "val_cost": best["cost"], "curve": curve}
        print(f"{name}: cheapest validation threshold {best['threshold']:.2f}, cost INR {best['cost']:,}")
    selected = min(chosen, key=lambda n: m["thresholds"][n]["val_cost"])       # chosen by VALIDATION cost
    m["selected_model"] = selected
    print("selected by validation cost:", selected)
    # only now: the test set, once, with the thresholds already fixed
    m["test"] = {}
    for name, model in models.items():
        pred = (model.predict_proba(Xte)[:, 1] >= chosen[name]).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        m["test"][name] = {"threshold": chosen[name], "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                           **{k: v for k, v in clf_metrics(yte, pred).items() if k != "accuracy"}, "cost": cost(yte, pred)}
        print(name, m["test"][name])
    n_test_churn = int(yte.sum())
    m["reference_policies"] = {"no_action": COST_FN * n_test_churn, "offer_everyone": COST_FP * int((yte == 0).sum())}
    sel = m["test"][selected]
    m["bars"] = {"cost_le_60pct_no_action": sel["cost"] <= 0.6 * m["reference_policies"]["no_action"],
                 "recall_ge_0.55": sel["recall"] >= 0.55, "f1_ge_0.50": sel["f1"] >= 0.50,
                 "cost_pct_of_no_action": round(100 * sel["cost"] / m["reference_policies"]["no_action"], 1)}
    print("reference policies:", m["reference_policies"], "bars:", m["bars"])

    header("Part B task 7 -- explain, persist, score")
    rf_best = gs_rf.best_estimator_
    names = rf_best.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf_best.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)
    m["rf_top5"] = {k: round(float(v), 3) for k, v in imp.head(5).items()}
    lr_best = gs_lr.best_estimator_
    coefs = pd.Series(lr_best.named_steps["clf"].coef_[0], index=lr_best.named_steps["prep"].get_feature_names_out())
    m["lr_coefficients"] = {k: round(float(v), 3) for k, v in coefs.sort_values().items()}
    print("RF top 5:", m["rf_top5"])
    print("LR coefs (tuned):", {k: m["lr_coefficients"][k] for k in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "num__recency_days"]})

    final = models[selected]
    path = os.path.join(OUT, "churn_model.joblib")
    joblib.dump(final, path)
    reloaded = joblib.load(path)
    p_orig, p_new = final.predict_proba(Xte)[:, 1], reloaded.predict_proba(Xte)[:, 1]
    same = bool(np.array_equal(p_orig, p_new) and np.array_equal(p_orig >= chosen[selected], p_new >= chosen[selected]))
    assert same
    m["reload_identical"] = same
    print(f"saved {path}; reloaded predictions identical: {same}")
    scores = pd.DataFrame({"subscriber_id": test["subscriber_id"].values, "churn_probability": p_orig, "churned": yte.values})
    scores.to_csv(os.path.join(OUT, "test_scores.csv"), index=False)
    print(f"wrote outputs/test_scores.csv ({len(scores)} rows)")
    m["selected_threshold"] = chosen[selected]
    save_metrics("part_b", m)


if __name__ == "__main__":
    main()
