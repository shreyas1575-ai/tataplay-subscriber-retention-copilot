"""Compare the pipeline's results with the brief's reference checkpoints and check every required output file.

Run last. Prints PASS/FAIL per checkpoint and exits non-zero if any check fails."""
import hashlib
import json
import os
import sqlite3
import sys

import joblib
import pandas as pd

from common import DB_PATH, METRICS, OUT, ROOT
from features import CHURN_FEATURES, LEAKAGE

results = []


def check(name, actual, expected, tol=None):
    """Record one checkpoint; tol=None means exact equality, otherwise |actual - expected| <= tol."""
    ok = (actual == expected) if tol is None else abs(float(actual) - float(expected)) <= tol
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: actual={actual} reference={expected}" + (f" (tol {tol})" if tol else ""))


def load(name):
    """Load outputs/metrics/<name>.json."""
    return json.load(open(os.path.join(METRICS, f"{name}.json")))


def main():
    a, b, c = load("part_a"), load("part_b"), load("part_c")
    dc, dcl, dx, dr, dp = (load(n) for n in ("part_d_client", "part_d_classify", "part_d_extract", "part_d_rag", "part_d_copilot"))

    print("--- Part A")
    f = a["audit"]["figures"]
    for k, v in {"subs_rows": 2415, "subs_exact_duplicates": 15, "subs_distinct_ids": 2400, "subs_blank_age": 99,
                 "subs_age_outside_10_100": 6, "subs_blank_payment_mode": 116, "subs_raw_city_spellings": 22,
                 "subs_raw_auto_renew_spellings": 6, "subs_blank_next_cycle": 516, "rech_rows": 13055,
                 "rech_exact_duplicates": 60, "rech_distinct_ids": 12995, "rech_amount_not_numeric": 366,
                 "rech_raw_status_spellings": 6, "rech_orphan_rows": 10}.items():
        check(k, f[k], v)
    cs = a["clean_subscribers"]["figures"]
    check("city counts", cs["city_counts"], {"Mumbai": 524, "Delhi": 436, "Chennai": 391, "Bengaluru": 386, "Hyderabad": 262, "Pune": 245, "Kolkata": 156})
    check("auto_renew counts", cs["auto_renew_counts"], {"No": 1355, "Yes": 1045})
    check("missing age / payment_mode", (cs["missing_age"], cs["missing_payment_mode"]), (104, 114))
    check("churned", (cs["churned"], cs["churn_rate_pct"]), (514, 21.42))
    cr = a["clean_recharges"]
    check("clean recharge rows", cr["figures"]["rows"], 12985)
    check("amounts rebuilt", cr["rules"]["amounts_rebuilt_from_monthly_recharge"], 364)
    check("status counts", cr["figures"]["status_counts"], {"success": 11442, "failed": 1422, "pending": 121})
    check("total success amount", cr["figures"]["total_success_amount_inr"], 6457573.0)
    q1 = {r["plan_name"]: (r["revenue_inr"], r["avg_amount_inr"], r["n_subscribers"]) for r in a["queries"]["Q1"]}
    check("Q1", q1, {"Premium": (1471199.0, 860.35, 339), "Standard": (1323622.0, 492.6, 559), "Standard HD": (1283471.0, 645.61, 407),
                     "Premium Plus": (1262398.0, 1075.3, 228), "Basic": (782554.0, 326.61, 493), "Basic Lite": (334329.0, 224.83, 298)})
    check("Q2", (a["queries"]["Q2"]["n_never_recharged"], a["queries"]["Q2"]["n_tenure_zero"]), (76, 68))
    check("Q3 rank1", a["queries"]["Q3"]["rank1_per_city"], {"Bengaluru": 10, "Chennai": 10, "Delhi": 5, "Hyderabad": 5, "Kolkata": 2, "Mumbai": 6, "Pune": 4})
    kol = [(r["subscriber_id"], r["total"], r["rnk"], r["dense_rnk"], r["row_num"]) for r in a["queries"]["Q3"]["kolkata_top4"]]
    check("Q3 Kolkata", kol, [("TP00074", 6876.0, 1, 1, 1), ("TP00917", 6876.0, 1, 1, 2), ("TP00143", 6582.0, 3, 2, 3), ("TP01355", 6582.0, 3, 2, 4)])
    check("Q4", (a["queries"]["Q4"]["n_rows"], a["queries"]["Q4"]["final_total"]), (5, 2490.0))

    print("--- Part B")
    check("recency missing", b["recency_missing"], 76)
    check("split", [(b["split"][k]["rows"], b["split"][k]["churners"]) for k in ("train", "validation", "test")], [(1440, 308), (480, 103), (480, 103)])
    check("leak acc", b["leakage"]["with_leakage"]["accuracy"], 0.983, 0.03)
    check("leak f1", b["leakage"]["with_leakage"]["f1"], 0.961, 0.03)
    check("no-leak acc", b["leakage"]["without_leakage"]["accuracy"], 0.82, 0.03)
    check("no-leak f1", b["leakage"]["without_leakage"]["f1"], 0.51, 0.03)
    check("output columns", b["preprocess"]["n_output_columns"], 31)
    check("median age", b["preprocess"]["learned_median_age"], 38.0)
    check("scaler mean tenure", b["preprocess"]["scaler_mean_tenure_train"], 22.65, 0.01)
    check("baseline", (b["baseline"]["accuracy"], b["baseline"]["f1"]), (0.785, 0.0))
    for k, v in {"accuracy": 0.833, "precision": 0.646, "recall": 0.495, "f1": 0.560}.items():
        check(f"logreg {k}", b["logreg_default"][k], v, 0.03)
    check("tree train acc", b["tree_default"]["train_accuracy"], 1.0)
    check("tree val f1", b["tree_default"]["val_f1"], 0.46, 0.03)
    check("forest val f1", b["forest_default"]["val_f1"], 0.51, 0.03)
    best_depth = max(b["depth_sweep"], key=lambda r: r["val_f1"])["max_depth"]
    check("best depth in 5..7", best_depth in (5, 6, 7), True)
    check("grid combos / fits", (b["grid"]["forest"]["n_combinations"], b["grid"]["forest"]["n_fits"]), (45, 225))
    check("LR CV F1", b["grid"]["logreg"]["cv_f1_mean"], 0.507, 0.03)
    check("RF CV F1", b["grid"]["forest"]["cv_f1_mean"], 0.434, 0.03)
    check("RF threshold", b["thresholds"]["random_forest"]["best_threshold"], 0.30, 0.10)
    check("LR threshold", b["thresholds"]["logistic_regression"]["best_threshold"], 0.20, 0.10)
    check("RF val cost", b["thresholds"]["random_forest"]["val_cost"], 51900, 5000)
    check("LR val cost", b["thresholds"]["logistic_regression"]["val_cost"], 56400, 5000)
    sel = b["test"][b["selected_model"]]
    check("bar: cost <= 74,160", sel["cost"] <= 74160, True)
    check("bar: recall >= 0.55", sel["recall"] >= 0.55, True)
    check("bar: F1 >= 0.50", sel["f1"] >= 0.50, True)
    check("reference policies", (b["reference_policies"]["no_action"], b["reference_policies"]["offer_everyone"]), (123600, 113100))
    check("top RF feature", list(b["rf_top5"])[0], "num__support_calls_90d")
    model = joblib.load(os.path.join(OUT, "churn_model.joblib"))
    used = set(model.named_steps["prep"].feature_names_in_)
    check("no leakage columns in saved model", used & set(LEAKAGE), set())
    check("saved model features", sorted(used), sorted(CHURN_FEATURES))
    ts = pd.read_csv(os.path.join(OUT, "test_scores.csv"))
    check("test_scores rows/cols", (len(ts), list(ts.columns)), (480, ["subscriber_id", "churn_probability", "churned"]))

    print("--- Part C")
    ref = {2: (3728.2, 0.420), 3: (2813.0, 0.346), 4: (2193.9, 0.340), 5: (1781.1, 0.343), 6: (1502.5, 0.344), 7: (1292.8, 0.364), 8: (1191.4, 0.336)}
    for r in c["kmeans_table"]:
        check(f"K={r['K']} inertia", r["inertia"], ref[r["K"]][0], 0.05 * ref[r["K"]][0])
        check(f"K={r['K']} silhouette", r["silhouette"], ref[r["K"]][1], 0.03)
    check("new subscriber agrees with predict", c["new_subscriber"]["agree"], True)
    check("new subscriber nearest distance", min(c["new_subscriber"]["distances"].values()), 0.15, 0.03)
    check("corr pairs > 0.9", len(c["corr_pairs_above_0.9"]), 5)
    check("spend split", (c["spend_split"]["train"], c["spend_split"]["test"]), (1508, 378))
    alphas = {r["model"]: r["best_alpha"] for r in c["spend_models"]}
    check("Ridge / Lasso alpha", (alphas["Ridge"], alphas["Lasso"]), (0.01, 0.1))
    for r in c["spend_models"]:
        check(f"{r['model']} test R2", r["test_r2"], 0.993, 0.005)
    check("Lasso zeros", sorted(c["lasso_zero"]), sorted(["tenure_months", "hours_watched_per_week", "channels_watched"]))
    check("stability LR std", c["stability"]["LinearRegression"]["std_ddof0"], 1.95, 0.2)
    check("stability Ridge std", c["stability"]["Ridge(alpha=30)"]["std_ddof0"], 0.90, 0.2)
    check("priority churned >= 9", c["priority"]["n_churned"] >= 9, True)
    check("segments.csv rows", len(pd.read_csv(os.path.join(OUT, "segments.csv"))), 2400)
    check("retention_priority.csv rows", len(pd.read_csv(os.path.join(OUT, "retention_priority.csv"))), 15)

    print("--- Part D")
    check("401 / 404", (dc["no_auth_status"], dc["wrong_url_status"]), (401, 404))
    check("length", dc["length_demo"]["finish_reason"], "length")
    check("stateless", (dc["stateless"]["alone"], dc["stateless"]["with_history"]), ("I do not know your name.", "Your name is Asha."))
    check("rate limit demo", (dc["rate_limit_demo"]["rate_limited_recovered"], dc["rate_limit_demo"]["posts"]), (3, 33))
    check("weak valid", dcl["weak"]["valid_labels"], 0)
    check("zero-shot", (dcl["zero_shot"]["valid_labels"], dcl["zero_shot"]["correct"]), (146, 123))
    check("few-shot", (dcl["few_shot"]["valid_labels"], dcl["few_shot"]["correct"]), (146, 142))
    check("classifier rate limits", dcl["few_shot"]["rate_limits_recovered"], 18)
    o = dx["outcomes"]
    check("extraction outcomes", (o["valid_first_attempt"], o["valid_after_one_retry"], o["manual_review"]), (118, 28, 4))
    ff = dx["first_attempt_failures"]
    check("first-attempt failures", (ff["total"], ff["invalid_json_prose"], ff.get("unreadable_ticket"), ff["schema_urgency"], ff["schema_category"]), (32, 12, 4, 6, 10))
    check("extraction rate limits", dx["rate_limits_recovered"], 23)
    check("refund / null id", (dx["valid_records"]["wants_refund_true"], dx["valid_records"]["null_subscriber_id"]), (31, 75))
    check("chunks 400/60", dr["chunks_400_60"]["total"], 13)
    check("top3 / top1 hits", (dr["retrieval"]["top3_hits"], dr["retrieval"]["top1_hits"]), (12, 12))
    check("answerable sim min", dr["retrieval"]["answerable_sim_min"], 0.334, 0.05)
    check("answerable sim max", dr["retrieval"]["answerable_sim_max"], 0.637, 0.05)
    for got, exp in zip(dr["retrieval"]["unanswerable_sims"], [0.069, -0.047, 0.295, 0.304]):
        check("unanswerable sim", got, exp, 0.05)
    check("keyword baseline", dr["retrieval"]["keyword_top1_hits"], 9, 1)
    check("grounded facts / fallbacks", (dr["grounded"]["answerable_with_fact"], dr["grounded"]["unanswerable_fallback"]), (12, 4))
    check("ungrounded identical", dr["grounded"]["distinct_ungrounded_answers"], 1)
    s = dr["chunks_200_30"]
    check("200/30", (s["total"], s["fact_in_top3"], s["answer_has_fact"]), (25, 11, 8))
    check("briefs valid", dp["n_valid"], 15)
    check("brief sources", dp["sources"], {"retention_offers_policy.txt": 15})

    print("--- Files")
    for p in ["generate_data.py", "mock_llm.py", "requirements.txt", ".gitignore", "README.md", "data/clean/subscribers.csv",
              "data/clean/recharges.csv", "data/clean/plans.csv", "data/tataplay.db", "sql/queries.sql", "outputs/churn_model.joblib",
              "outputs/test_scores.csv", "outputs/segments.csv", "outputs/retention_priority.csv", "outputs/ticket_classification.csv",
              "outputs/ticket_extractions.jsonl", "outputs/rag_eval.csv", "outputs/retention_briefs.jsonl", "src/llm_client.py", "src/copilot.py"]:
        check(f"exists {p}", os.path.exists(os.path.join(ROOT, p)), True)
    for p, n in [("outputs/ticket_extractions.jsonl", 150), ("outputs/retention_briefs.jsonl", 15)]:
        check(f"{p} lines parse", sum(1 for line in open(os.path.join(ROOT, p)) if json.loads(line)), n)
    con = sqlite3.connect(DB_PATH)
    check("db tables", sorted(r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")), ["plans", "recharges", "subscribers"])
    con.close()
    sha = {f: hashlib.sha256(open(os.path.join(ROOT, f), "rb").read()).hexdigest() for f in ("generate_data.py", "mock_llm.py")}
    check("generate_data.py unmodified", sha["generate_data.py"], "488ef67f81bc6129df8afd788ea3ffcfbbf47c9a584bdae4c7505617e521d7aa")
    check("mock_llm.py unmodified", sha["mock_llm.py"], "479540e09ba63011a2e603b32583aacb0339210c264be0295a0b296b809d3ffb")

    print(f"\n{sum(results)} of {len(results)} checks passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
