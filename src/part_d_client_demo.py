"""Part D task 1 -- demonstrations of llm_client.call_llm against the offline mock."""
from common import header, save_metrics  # common puts the repo root on sys.path
import llm_client as lc
import mock_llm


def main():
    """Run the four required demonstrations, each after mock_llm.reset()."""
    m = {}
    hello = [{"role": "user", "content": "Hello"}]

    header("Part D task 1a -- 401 and 404 are raised without retry")
    mock_llm.reset(); lc.reset_stats()
    try:
        lc.call_llm_full(hello, headers={"Content-Type": "application/json"})     # no Authorization header
    except lc.LLMError as e:
        m["no_auth_status"] = e.status_code
        print("no Authorization header ->", e)
    mock_llm.reset(); lc.reset_stats()
    try:
        lc.call_llm_full(hello, url="https://openrouter.ai/api/v1/wrong")
    except lc.LLMError as e:
        m["wrong_url_status"] = e.status_code
        print("wrong URL ->", e)
    m["posts_for_errors"] = lc.STATS["posts"]

    header("Part D task 1b -- max_tokens=3 gives finish_reason 'length'")
    mock_llm.reset(); lc.reset_stats()
    r = lc.call_llm_full(hello, max_tokens=3)
    m["length_demo"] = {"finish_reason": r["finish_reason"], "text": r["text"]}
    print(m["length_demo"])

    header("Part D task 1c -- the model is stateless")
    mock_llm.reset(); lc.reset_stats()
    alone = lc.call_llm([{"role": "user", "content": "What is my name?"}])
    with_history = lc.call_llm([{"role": "user", "content": "My name is Asha."},
                                {"role": "assistant", "content": "Nice to meet you, Asha."},
                                {"role": "user", "content": "What is my name?"}])
    m["stateless"] = {"alone": alone, "with_history": with_history}
    print(m["stateless"])

    header("Part D task 1d -- 30 calls, rate limits recovered by retry")
    mock_llm.reset(); lc.reset_stats()
    for _ in range(30):
        lc.call_llm(hello)
    m["rate_limit_demo"] = {"calls": 30, "rate_limited_recovered": lc.STATS["rate_limited"], "posts": lc.STATS["posts"],
                            "mock_counter": mock_llm._state["calls"]}
    print(m["rate_limit_demo"])
    save_metrics("part_d_client", m)


if __name__ == "__main__":
    main()
