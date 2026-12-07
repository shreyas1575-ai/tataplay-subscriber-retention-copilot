"""Part A -- audit, clean, store and query the raw Tata Play exports.

Reads data/raw/*.csv, writes data/clean/{subscribers,recharges,plans}.csv and data/tataplay.db,
then runs the four queries in sql/queries.sql. No missing value is filled here (imputation happens
inside the Part B pipeline after the split)."""
import os
import re
import shutil
import sqlite3

import pandas as pd

from common import CLEAN, DB_PATH, RAW, SQL_PATH, header, save_metrics

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)

CITY_MAP = {"bangalore": "Bengaluru", "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata",
            "new delhi": "Delhi", "hyd": "Hyderabad", "chennai": "Chennai", "mumbai": "Mumbai",
            "bengaluru": "Bengaluru", "delhi": "Delhi", "hyderabad": "Hyderabad", "pune": "Pune", "kolkata": "Kolkata"}
AUTO_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def audit_table(name, df):
    """Print shape, dtypes and per-column missing count / percentage; return them as a dict."""
    print(f"\n{name}: shape = {df.shape}")
    miss = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                         "missing_pct": (df.isna().mean() * 100).round(2)})
    print(miss.to_string())
    return {"shape": list(df.shape), "columns": miss.reset_index().rename(columns={"index": "column"}).to_dict("records")}


def load_raw():
    """Read the raw CSVs; text columns stay as text so raw spellings are preserved exactly."""
    subs = pd.read_csv(os.path.join(RAW, "subscribers.csv"),
                       dtype={"city": "string", "auto_renew": "string", "payment_mode": "string"})
    rech = pd.read_csv(os.path.join(RAW, "recharges.csv"), dtype={"amount_inr": "string", "status": "string"})
    plans = pd.read_csv(os.path.join(RAW, "plans.csv"))
    return subs, rech, plans


def audit(subs, rech):
    """Task 2: raw-data audit figures."""
    header("Part A task 2 -- audit of the raw tables")
    m = {"subscribers": audit_table("subscribers.csv", subs), "recharges": audit_table("recharges.csv", rech)}
    age_num = pd.to_numeric(subs["age"], errors="coerce")
    amt_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
    figs = {
        "subs_rows": len(subs),
        "subs_exact_duplicates": int(subs.duplicated().sum()),
        "subs_distinct_ids": int(subs["subscriber_id"].nunique()),
        "subs_blank_age": int(subs["age"].isna().sum()),
        "subs_age_outside_10_100": int(((age_num < 10) | (age_num > 100)).sum()),
        "subs_blank_payment_mode": int(subs["payment_mode"].isna().sum()),
        "subs_raw_city_spellings": int(subs["city"].nunique()),
        "subs_raw_auto_renew_spellings": int(subs["auto_renew"].nunique()),
        "subs_blank_next_cycle": int(subs["next_cycle_recharge_inr"].isna().sum()),
        "rech_rows": len(rech),
        "rech_exact_duplicates": int(rech.duplicated().sum()),
        "rech_distinct_ids": int(rech["recharge_id"].nunique()),
        "rech_amount_not_numeric": int(amt_num.isna().sum()),
        "rech_raw_status_spellings": int(rech["status"].nunique()),
        "rech_orphan_rows": int((~rech["subscriber_id"].isin(subs["subscriber_id"])).sum()),
    }
    print("\nAudit figures:")
    for k, v in figs.items():
        print(f"  {k:32s} {v}")
    print("  raw city spellings:", sorted(subs["city"].dropna().unique().tolist()))
    print("  raw auto_renew spellings:", sorted(subs["auto_renew"].dropna().unique().tolist()))
    print("  raw status spellings:", sorted(rech["status"].dropna().unique().tolist()))
    m["figures"] = figs
    return m


def clean_subscribers(subs):
    """Task 3: dedupe, standardise city and auto_renew, null out impossible ages. Returns (clean_df, rule_log)."""
    header("Part A task 3 -- clean subscribers")
    log = {}
    n0 = len(subs)
    s = subs.drop_duplicates().copy()
    log["duplicate_rows_removed"] = n0 - len(s)
    raw_city = s["city"].copy()
    key = s["city"].str.strip().str.lower()
    s["city"] = key.map(CITY_MAP)
    assert s["city"].notna().all(), "unmapped city spelling"
    log["city_values_changed"] = int((raw_city != s["city"]).sum())
    raw_auto = s["auto_renew"].copy()
    s["auto_renew"] = s["auto_renew"].str.strip().str.lower().map(AUTO_MAP)
    assert s["auto_renew"].notna().all(), "unmapped auto_renew spelling"
    log["auto_renew_values_changed"] = int((raw_auto != s["auto_renew"]).sum())
    age = pd.to_numeric(s["age"], errors="coerce")
    bad = (age < 10) | (age > 100)
    log["ages_set_to_missing"] = int(bad.sum())
    s["age"] = age.mask(bad)
    s["city"] = s["city"].astype(object)
    s["auto_renew"] = s["auto_renew"].astype(object)
    s["payment_mode"] = s["payment_mode"].astype(object)
    s = s.reset_index(drop=True)                       # keep the raw file order (row order feeds the Part B split)
    figs = {"rows": len(s), "city_counts": s["city"].value_counts().to_dict(),
            "auto_renew_counts": s["auto_renew"].value_counts().to_dict(),
            "missing_age": int(s["age"].isna().sum()), "missing_payment_mode": int(s["payment_mode"].isna().sum()),
            "churned": int(s["churned"].sum()), "churn_rate_pct": round(100 * s["churned"].mean(), 2)}
    for k, v in {**log, **figs}.items():
        print(f"  {k:28s} {v}")
    return s, {"rules": log, "figures": figs}


def parse_amount(text):
    """Return the amount as a float if the raw text is a plain number, else None."""
    t = str(text).strip()
    return float(t) if re.fullmatch(r"-?\d+(\.\d+)?", t) else None


def clean_recharges(rech, subs_clean):
    """Task 4: dedupe, drop orphans, lower-case status, convert/rebuild amounts, parse dates."""
    header("Part A task 4 -- clean recharges")
    log = {}
    n0 = len(rech)
    r = rech.drop_duplicates().copy()
    log["duplicate_rows_removed"] = n0 - len(r)
    n1 = len(r)
    r = r[r["subscriber_id"].isin(subs_clean["subscriber_id"])].copy()
    log["orphan_rows_removed"] = n1 - len(r)
    raw_status = r["status"].copy()
    r["status"] = r["status"].str.strip().str.lower().astype(object)
    log["status_values_changed"] = int((raw_status != r["status"]).sum())
    parsed = r["amount_inr"].map(parse_amount)
    monthly = r["subscriber_id"].map(subs_clean.set_index("subscriber_id")["monthly_recharge_inr"])
    rebuild = parsed.isna()
    log["amounts_rebuilt_from_monthly_recharge"] = int(rebuild.sum())
    r["amount_inr"] = parsed.where(~rebuild, monthly).astype(float)
    r["recharge_date"] = pd.to_datetime(r["recharge_date"], format="%Y-%m-%d")
    log["dates_parsed"] = int(r["recharge_date"].notna().sum())
    r = r.reset_index(drop=True)
    figs = {"rows": len(r), "status_counts": r["status"].value_counts().to_dict(),
            "total_success_amount_inr": float(r.loc[r["status"] == "success", "amount_inr"].sum())}
    for k, v in {**log, **figs}.items():
        print(f"  {k:38s} {v}")
    return r, {"rules": log, "figures": figs}


def split_sql(path):
    """Split sql/queries.sql into {name: query} using the '-- name: Qn' markers."""
    text = open(path).read()
    parts = re.split(r"^-- name:\s*(\w+)\s*$", text, flags=re.M)
    return {parts[i]: parts[i + 1].strip().rstrip(";") for i in range(1, len(parts), 2)}


def store_and_query(subs, rech, plans):
    """Task 5: write the SQLite database and run Q1-Q4."""
    header("Part A task 5 -- store in SQLite and query")
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    con = sqlite3.connect(DB_PATH)
    r = rech.copy()
    r["recharge_date"] = r["recharge_date"].dt.strftime("%Y-%m-%d")      # ISO text sorts correctly in SQL
    subs.to_sql("subscribers", con, index=False)
    r.to_sql("recharges", con, index=False)
    plans.to_sql("plans", con, index=False)
    for t in ("subscribers", "recharges", "plans"):
        print(f"  table {t}: {con.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0]} rows")
    q = split_sql(SQL_PATH)
    out = {}

    q1 = pd.read_sql_query(q["Q1"], con)
    print("\nQ1 revenue by plan\n" + q1.to_string(index=False))
    succ = rech[rech["status"] == "success"].merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id").merge(plans, on="plan_id")
    g = succ.groupby("plan_name")["amount_inr"].agg(["sum", "mean"]).loc["Premium"]
    n_prem = succ.loc[succ["plan_name"] == "Premium", "subscriber_id"].nunique()
    print(f"  pandas check (Premium): sum={g['sum']:.0f} mean={g['mean']:.2f} distinct={n_prem}")
    row = q1.set_index("plan_name").loc["Premium"]
    assert abs(row["revenue_inr"] - g["sum"]) < 1e-6 and row["n_subscribers"] == n_prem
    out["Q1"] = q1.to_dict("records")
    out["Q1_pandas_check_premium"] = {"sum": float(g["sum"]), "mean": round(float(g["mean"]), 2), "distinct": int(n_prem)}

    q2 = pd.read_sql_query(q["Q2"], con)
    out["Q2"] = {"n_never_recharged": len(q2), "n_tenure_zero": int((q2["tenure_months"] == 0).sum())}
    print(f"\nQ2 never successfully recharged: {len(q2)} subscribers, {out['Q2']['n_tenure_zero']} with tenure_months = 0")

    q3 = pd.read_sql_query(q["Q3"], con)
    rank1 = q3[q3["rnk"] == 1].groupby("city").size().to_dict()
    rn1 = q3[q3["row_num"] == 1].groupby("city").size().to_dict()
    kol = q3[q3["city"] == "Kolkata"].head(4)
    print(f"\nQ3 subscribers with RANK()=1 per city: {rank1}")
    print(f"   ROW_NUMBER()=1 per city: {rn1}")
    print("   Kolkata first four rows:\n" + kol.to_string(index=False))
    out["Q3"] = {"rank1_per_city": rank1, "rownum1_per_city": rn1, "kolkata_top4": kol.to_dict("records")}

    q4 = pd.read_sql_query(q["Q4"], con)
    print("\nQ4 running total for TP00010\n" + q4.to_string(index=False))
    out["Q4"] = {"rows": q4.to_dict("records"), "n_rows": len(q4), "final_total": float(q4["running_total"].iloc[-1])}
    con.close()
    return out


def main():
    subs_raw, rech_raw, plans = load_raw()
    m = {"audit": audit(subs_raw, rech_raw)}
    subs, m["clean_subscribers"] = clean_subscribers(subs_raw)
    rech, m["clean_recharges"] = clean_recharges(rech_raw, subs)
    subs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
    out_r = rech.copy()
    out_r["recharge_date"] = out_r["recharge_date"].dt.strftime("%Y-%m-%d")
    out_r.to_csv(os.path.join(CLEAN, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW, "plans.csv"), os.path.join(CLEAN, "plans.csv"))
    print("\nWrote data/clean/subscribers.csv, data/clean/recharges.csv, data/clean/plans.csv")
    m["queries"] = store_and_query(subs, rech, plans)
    save_metrics("part_a", m)
    print("\nPart A done. Wrote data/tataplay.db")


if __name__ == "__main__":
    main()
