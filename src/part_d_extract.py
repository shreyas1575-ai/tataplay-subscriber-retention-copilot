"""Part D task 3 -- validated structured extraction with retry and graceful failure."""
import json
import os
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

from common import OUT, RAW, header, save_metrics
import llm_client as lc
import mock_llm

MAX_RETRIES = 2


class TicketRecord(BaseModel):
    """Structured fields extracted from one support ticket."""
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def pydantic_demo():
    """Show coercion and the two kinds of validation error on hand-made inputs."""
    out = {}
    r = TicketRecord(subscriber_id=None, category="billing", urgency="3", wants_refund=False)
    out["urgency_string_3"] = {"urgency": r.urgency, "type": type(r.urgency).__name__}
    print('urgency="3" ->', r.urgency, type(r.urgency).__name__)
    for name, kw in [("urgency_9", {"category": "billing", "urgency": 9}), ("category_refund", {"category": "refund", "urgency": 3})]:
        try:
            TicketRecord(subscriber_id=None, wants_refund=False, **kw)
        except ValidationError as e:
            errs = [{"field": ".".join(map(str, x["loc"])), "type": x["type"], "msg": x["msg"]} for x in e.errors()]
            out[name] = errs
            print(name, "-> ValidationError", errs)
    return out


def build_chain(parser):
    """System message (TICKET EXTRACTOR + format instructions via partial), human = ticket text only, then llm, then parser."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. You extract structured fields from one customer support ticket of a satellite TV "
                   "provider. Reply with a single JSON object and nothing else.\n{format_instructions}"),
        ("human", "{ticket}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    last = {}

    def llm_step(prompt_value):
        """Call the model and remember the raw reply so a retry can show it back to the model."""
        msgs = lc.prompt_value_to_messages(prompt_value)
        last["messages"], last["reply"] = msgs, lc.call_llm(msgs)
        return last["reply"]

    return prompt | llm_step | parser, last


def failure_kind(reply):
    """Classify a failed reply: not valid JSON, or valid JSON that breaks the schema (and which field)."""
    try:
        obj = json.loads(reply)
    except Exception:
        return "unreadable_ticket" if reply.startswith("I am unable") else "invalid_json_prose"
    if isinstance(obj, dict) and not (isinstance(obj.get("urgency"), int) and 1 <= obj["urgency"] <= 5):
        return "schema_urgency"
    return "schema_category"


def extract(ticket_text, chain, last, parser):
    """Extract one ticket with up to MAX_RETRIES corrective retries. Returns (status, attempts, record, first_failure)."""
    try:
        return "valid", 1, chain.invoke({"ticket": ticket_text}), None
    except OutputParserException as e:
        first = failure_kind(last["reply"])
        msgs, err = list(last["messages"]), e
    for attempt in range(2, MAX_RETRIES + 2):
        msgs += [{"role": "assistant", "content": last["reply"]},
                 {"role": "user", "content": f"VALIDATION ERROR: {str(err).splitlines()[0]} Reply again with one JSON object that matches the schema."}]
        last["reply"] = lc.call_llm(msgs)
        try:
            return "valid", attempt, parser.parse(last["reply"]), first
        except OutputParserException as e:
            err = e
    return "manual_review", MAX_RETRIES + 1, None, first


def main():
    header("Part D task 3 -- Pydantic behaviour on hand-made inputs")
    m = {"pydantic_demo": pydantic_demo()}
    header("Part D task 3 -- extract all 150 tickets in file order")
    tickets = pd.read_csv(os.path.join(RAW, "tickets.csv"))
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    chain, last = build_chain(parser)
    mock_llm.reset(); lc.reset_stats()
    rows, firsts = [], Counter()
    for tid, text in zip(tickets["ticket_id"], tickets["text"]):
        status, attempts, rec, first = extract(text, chain, last, parser)
        if first:
            firsts[first] += 1
        rows.append({"ticket_id": tid, "status": status, "attempts": attempts,
                     "record": json.loads(rec.model_dump_json()) if rec else None})
    with open(os.path.join(OUT, "ticket_extractions.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    df = pd.DataFrame(rows)
    valid = [r["record"] for r in rows if r["record"]]
    m["outcomes"] = {"valid_first_attempt": int(((df.status == "valid") & (df.attempts == 1)).sum()),
                     "valid_after_one_retry": int(((df.status == "valid") & (df.attempts == 2)).sum()),
                     "valid_after_two_retries": int(((df.status == "valid") & (df.attempts == 3)).sum()),
                     "manual_review": int((df.status == "manual_review").sum()),
                     "manual_review_ids": df.loc[df.status == "manual_review", "ticket_id"].tolist()}
    m["first_attempt_failures"] = {"total": sum(firsts.values()), **dict(firsts)}
    m["rate_limits_recovered"] = lc.STATS["rate_limited"]
    m["valid_records"] = {"n": len(valid), "wants_refund_true": sum(v["wants_refund"] for v in valid),
                          "null_subscriber_id": sum(v["subscriber_id"] is None for v in valid),
                          "category_counts": dict(Counter(v["category"] for v in valid))}
    for k in ("outcomes", "first_attempt_failures", "rate_limits_recovered", "valid_records"):
        print(k, m[k])
    save_metrics("part_d_extract", m)


if __name__ == "__main__":
    main()
