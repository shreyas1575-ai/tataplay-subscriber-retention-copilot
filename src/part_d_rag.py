"""Part D task 4 -- chunking, retrieval evaluation, keyword baseline, grounding and the chunk-size experiment."""
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

from common import OUT, RAW, header, save_metrics
import llm_client as lc
import mock_llm
import rag


def keyword_baseline(question, policies):
    """File sharing the most non-stop words with the question; ties go to the alphabetically first file."""
    q = set(re.findall(r"[a-z]+", question.lower())) - mock_llm.STOP
    scores = {f: len(q & set(re.findall(r"[a-z]+", t.lower()))) for f, t in policies.items()}
    return sorted(scores, key=lambda f: (-scores[f], f))[0]


def main():
    m = {}
    policies = rag.load_policies()
    header("Part D task 4a -- chunking 400/60")
    counts = {f: len(rag.chunk_text(t)) for f, t in policies.items()}
    m["chunks_400_60"] = {"total": sum(counts.values()), "per_file": counts}
    print(m["chunks_400_60"])

    header("Part D task 4b/c -- retrieval evaluation (ONNXMiniLM_L6_V2, cosine)")
    col = rag.default_collection()
    ev = pd.read_csv(os.path.join(RAW, "policy_eval.csv"), keep_default_na=False)
    ans_mask = ev["expected_file"] != ""
    rows = []
    for q, f in zip(ev["question"], ev["expected_file"]):
        hits = rag.retrieve(q, 3, col)
        rows.append({"question": q, "expected_file": f, "top1_source": hits[0]["source"],
                     "top1_similarity": round(hits[0]["similarity"], 3),
                     "hit_at_3": (f in [h["source"] for h in hits]) if f else None,
                     "keyword_top1": keyword_baseline(q, policies), "hits": hits})
    r = pd.DataFrame(rows)
    a, u = r[ans_mask], r[~ans_mask]
    m["retrieval"] = {"top3_hits": int(a["hit_at_3"].sum()), "top1_hits": int((a["top1_source"] == a["expected_file"]).sum()),
                      "answerable_sim_min": float(a["top1_similarity"].min()), "answerable_sim_max": float(a["top1_similarity"].max()),
                      "answerable_sim_mean": round(float(a["top1_similarity"].mean()), 3),
                      "unanswerable_sims": u["top1_similarity"].tolist(),
                      "keyword_top1_hits": int((a["keyword_top1"] == a["expected_file"]).sum())}
    print(r[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "keyword_top1"]].to_string(index=False))
    print(m["retrieval"])

    header("Part D task 4d -- threshold and grounded vs ungrounded answers")
    lo_ans, hi_un = m["retrieval"]["answerable_sim_min"], max(m["retrieval"]["unanswerable_sims"])
    threshold = round((lo_ans + hi_un) / 2, 3)
    m["threshold"] = {"value": threshold, "lowest_answerable": lo_ans, "highest_unanswerable": hi_un, "window": round(lo_ans - hi_un, 3)}
    print(m["threshold"])
    mock_llm.reset(); lc.reset_stats()
    grounded = [rag.answer(q, threshold, col)[0] for q in ev["question"]]
    mock_llm.reset(); lc.reset_stats()
    ungrounded = [rag.answer(q, threshold, col, grounded=False)[0] for q in ev["question"]]
    r["grounded_answer"], r["ungrounded_answer"] = grounded, ungrounded
    fact_ok = [rag.contains_fact(g, fct) for g, fct, am in zip(grounded, ev["expected_fact"], ans_mask) if am]
    m["grounded"] = {"answerable_with_fact": int(sum(fact_ok)),
                     "unanswerable_fallback": int(sum(g == rag.FALLBACK for g, am in zip(grounded, ans_mask) if not am)),
                     "distinct_ungrounded_answers": len(set(ungrounded)), "ungrounded_example": ungrounded[0]}
    print(m["grounded"])
    for q, g in zip(ev["question"], grounded):
        print(f"  Q: {q}\n     A: {' '.join(g.split())}")
    r[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer", "ungrounded_answer"]].to_csv(
        os.path.join(OUT, "rag_eval.csv"), index=False)

    header("Part D task 4e -- chunk size 200/30")
    small = rag.build_collection(200, 30)
    m["chunks_200_30"] = {"total": small.count(), "per_file": {f: len(rag.chunk_text(t, 200, 30)) for f, t in policies.items()}}
    mock_llm.reset(); lc.reset_stats()
    in_chunks, ans_ok, detail = 0, 0, []
    for q, fct in zip(ev.loc[ans_mask, "question"], ev.loc[ans_mask, "expected_fact"]):
        hits = rag.retrieve(q, 3, small)
        found = any(rag.contains_fact(h["text"], fct) for h in hits)
        g = rag.answer(q, threshold, small)[0]
        ok = rag.contains_fact(g, fct)
        in_chunks += found; ans_ok += ok
        detail.append({"question": q, "fact": fct, "fact_in_top3": found, "answer_has_fact": ok,
                       "top1_similarity": round(hits[0]["similarity"], 3), "answer": " ".join(g.split())})
    m["chunks_200_30"].update({"fact_in_top3": in_chunks, "answer_has_fact": ans_ok, "detail": detail})
    print({k: v for k, v in m["chunks_200_30"].items() if k != "detail"})
    print(pd.DataFrame(detail)[["fact", "fact_in_top3", "answer_has_fact", "top1_similarity"]].to_string(index=False))
    save_metrics("part_d_rag", m)


if __name__ == "__main__":
    main()
