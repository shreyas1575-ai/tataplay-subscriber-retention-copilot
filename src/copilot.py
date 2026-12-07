"""copilot.py -- Part D task 5: the Retention Copilot.

build_brief(subscriber_id) combines the SQLite database (Part A), the saved churn model (Part B), the segments and
priority list (Part C) and policy retrieval (Part D task 4) into a validated retention brief."""
import json
import os
import sqlite3
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

from common import DB_PATH, OUT, header, save_metrics
from features import CHURN_FEATURES, build_feature_table
import llm_client as lc
import mock_llm
import rag

MAX_RETRIES = 2
POLICY_FILES = set(rag.load_policies())
SYSTEM = ("RETENTION BRIEF. You write a retention brief for the retention desk. Reply with one JSON object only, with "
          "the keys subscriber_id, risk_band, recommended_action and policy_source. Use only the policy context provided; "
          "policy_source must be the file name of the policy that supports the action.")


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the model."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


_parser = PydanticOutputParser(pydantic_object=RetentionBrief)
_model = joblib.load(os.path.join(OUT, "churn_model.joblib"))
_scores = pd.read_csv(os.path.join(OUT, "test_scores.csv")).set_index("subscriber_id")
_segments = pd.read_csv(os.path.join(OUT, "segments.csv")).set_index("subscriber_id")


def risk_band(p):
    """High if p >= 0.40, Medium if p >= 0.20, else Low."""
    return "High" if p >= 0.40 else ("Medium" if p >= 0.20 else "Low")


def read_subscriber(con, sid):
    """Read the subscriber row, its recharges and its failed-recharge count from SQLite (NULL sums -> 0)."""
    sub = pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id = ?", con, params=(sid,))
    rech = pd.read_sql_query("SELECT * FROM recharges WHERE subscriber_id = ? AND recharge_date <= '2026-03-31'", con, params=(sid,))
    n_failed = con.execute("SELECT COALESCE(SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END), 0) FROM recharges "
                           "WHERE subscriber_id = ? AND recharge_date <= '2026-03-31'", (sid,)).fetchone()[0]
    sub = sub.replace({None: np.nan})                 # SQLite NULL arrives as None; the pipeline needs NaN
    return sub, rech, int(n_failed)


def facts_message(facts, hits):
    """User message: FACTS block, blank line, POLICY CONTEXT with [file] headers."""
    lines = "\n".join(f"{k}: {facts[k]}" for k in ("subscriber_id", "risk_band", "tenure_months", "failed_recharges_6m", "segment"))
    return f"FACTS:\n{lines}\n\nPOLICY CONTEXT:\n{rag.format_context(hits)}"


def generate(messages):
    """Call the model and validate with RetentionBrief; retry up to MAX_RETRIES times with VALIDATION ERROR feedback."""
    msgs = list(messages)
    for attempt in range(1, MAX_RETRIES + 2):
        reply = lc.call_llm(msgs)
        try:
            return _parser.parse(reply), attempt
        except OutputParserException as e:
            msgs += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": f"VALIDATION ERROR: {str(e).splitlines()[0]}"}]
    return None, MAX_RETRIES + 1


def expected_action(band, tenure, n_failed):
    """The rule verifiable from retention_offers_policy.txt (used as an independent check)."""
    if band != "High":
        return "No retention offer applies"
    if n_failed >= 3:
        return "auto-renew setup call"
    return "loyalty discount of 15 percent" if tenure >= 12 else "free add-on pack for 2 months"


def build_brief(subscriber_id):
    """Build, validate and consistency-check the retention brief for one subscriber."""
    con = sqlite3.connect(DB_PATH)
    sub, rech, n_failed = read_subscriber(con, subscriber_id)
    con.close()
    row = build_feature_table(sub, rech)                         # same feature function as Part B
    assert int(row["n_failed_6m"].iloc[0]) == n_failed
    tenure = int(row["tenure_months"].iloc[0])
    p_file = float(_scores.loc[subscriber_id, "churn_probability"])
    p_model = float(_model.predict_proba(row[CHURN_FEATURES])[:, 1][0])
    assert round(p_file, 4) == round(p_model, 4), (subscriber_id, p_file, p_model)
    band = risk_band(p_file)
    segment = _segments.loc[subscriber_id, "segment_name"]
    query = f"retention offer for a {band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    hits = rag.retrieve(query, 3)
    facts = {"subscriber_id": subscriber_id, "risk_band": band, "tenure_months": tenure,
             "failed_recharges_6m": n_failed, "segment": segment}
    brief, attempts = generate([{"role": "system", "content": SYSTEM}, {"role": "user", "content": facts_message(facts, hits)}])
    checks = {}
    if brief:
        checks = {"subscriber_id_matches": brief.subscriber_id == subscriber_id, "risk_band_matches": brief.risk_band == band,
                  "policy_source_is_real_file": brief.policy_source in POLICY_FILES,
                  "follows_rule": expected_action(band, tenure, n_failed) in brief.recommended_action}
    return {"subscriber_id": subscriber_id, "facts": {**facts, "churn_probability": round(p_file, 4),
                                                      "rescored_probability": round(p_model, 4)},
            "retrieved_sources": [h["source"] for h in hits], "attempts": attempts,
            "status": "valid" if brief and all(checks.values()) else ("inconsistent" if brief else "manual_review"),
            "checks": checks, "brief": json.loads(brief.model_dump_json()) if brief else None}


def main():
    header("Part D task 5 -- retention briefs for the 15 priority subscribers")
    pri = pd.read_csv(os.path.join(OUT, "retention_priority.csv"))
    mock_llm.reset(); lc.reset_stats()
    results = [build_brief(s) for s in pri["subscriber_id"]]
    with open(os.path.join(OUT, "retention_briefs.jsonl"), "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    df = pd.DataFrame([{**r["facts"], "status": r["status"], "action": r["brief"]["recommended_action"] if r["brief"] else None,
                        "source": r["brief"]["policy_source"] if r["brief"] else None} for r in results])
    print(df.to_string(index=False))
    m = {"n_valid": int((df.status == "valid").sum()), "per_risk_band": df["risk_band"].value_counts().to_dict(),
         "per_action": df["action"].value_counts().to_dict(), "sources": df["source"].value_counts().to_dict(),
         "rate_limits_recovered": lc.STATS["rate_limited"], "table": df.to_dict("records")}
    print({k: v for k, v in m.items() if k != "table"})
    save_metrics("part_d_copilot", m)


if __name__ == "__main__":
    main()
