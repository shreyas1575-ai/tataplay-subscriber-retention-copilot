"""Part D task 2 -- prompt design and few-shot ticket classification (LangChain prompt | function | parser)."""
import os

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from common import OUT, RAW, header, save_metrics
import llm_client as lc
import mock_llm

LABELS = ["billing", "signal", "plan_change", "cancellation"]
WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a support-desk triage assistant for a satellite TV and broadband provider. "
          "Your task is to read one customer ticket and assign it to exactly one category. "
          "The only allowed labels are: billing, signal, plan_change, cancellation. "
          "Respond with only the label, in lower case, with no other words or punctuation. "
          "Do not create new labels; if unsure, choose the closest of the four allowed labels.")


def few_shot_prompt(examples):
    """Strong prompt followed by the labelled examples in the exact 'Ticket: ...' / 'Label: ...' form the mock reads."""
    shots = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(examples["text"], examples["label"]))
    return STRONG + "\n\nExamples:\n\n" + shots


def make_chain(system_text):
    """Build prompt | llm function | StrOutputParser for one system prompt."""
    safe = system_text.replace("{", "{{").replace("}", "}}")          # keep literal braces out of template variables
    prompt = ChatPromptTemplate.from_messages([("system", safe), ("human", "{ticket}")])
    return prompt | lc.llm_from_prompt | StrOutputParser()


def run(chain, texts):
    """Classify every ticket after mock_llm.reset(); return outputs and the number of recovered rate limits."""
    mock_llm.reset(); lc.reset_stats()
    outs = [chain.invoke({"ticket": t}).strip() for t in texts]
    return outs, lc.STATS["rate_limited"]


def main():
    tickets = pd.read_csv(os.path.join(RAW, "tickets.csv"))
    examples = pd.read_csv(os.path.join(RAW, "few_shot_examples.csv"))
    readable = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)
    header(f"Part D task 2 -- classify {len(readable)} readable tickets with three prompts")
    m, preds = {"n_readable": len(readable)}, {}
    for name, sys_text in [("weak", WEAK), ("zero_shot", STRONG), ("few_shot", few_shot_prompt(examples))]:
        outs, rl = run(make_chain(sys_text), readable["text"].tolist())
        valid = sum(o in LABELS for o in outs)
        correct = sum(o == t for o, t in zip(outs, readable["true_category"]))
        m[name] = {"valid_labels": valid, "correct": correct, "accuracy_pct": round(100 * correct / len(readable), 2),
                   "rate_limits_recovered": rl, "example_output": outs[0]}
        preds[name] = outs
        print(name, m[name])
    out = pd.DataFrame({"ticket_id": readable["ticket_id"], "true_category": readable["true_category"],
                        "zero_shot": preds["zero_shot"], "few_shot": preds["few_shot"]})
    out.to_csv(os.path.join(OUT, "ticket_classification.csv"), index=False)
    wrong = readable.assign(few_shot=preds["few_shot"]).query("few_shot != true_category")
    m["few_shot_wrong"] = wrong[["ticket_id", "text", "true_category", "few_shot"]].to_dict("records")
    print("\nfew-shot still wrong:\n" + wrong[["ticket_id", "text", "true_category", "few_shot"]].to_string(index=False))
    save_metrics("part_d_classify", m)


if __name__ == "__main__":
    main()
