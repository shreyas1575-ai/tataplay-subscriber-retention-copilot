# Progress

## Status: complete — all Parts A–D implemented, executed and validated

| Step | Status |
|---|---|
| Supplied files extracted verbatim from the brief (`generate_data.py`, `mock_llm.py`); SHA-256 checked in `src/validate.py` | done |
| `python generate_data.py` prints the exact expected line | done |
| Part A — audit, cleaning, SQLite, Q1–Q4 | done, all references exact |
| Part B — features, split, leakage, preprocessing, models, CV tuning, cost threshold, test, persistence | done, all references matched (most exactly) |
| Part C — K-means, profile/assign, correlation, Linear/Ridge/Lasso, stability, revenue at risk | done, all references matched |
| Part D — client + demos, classification, extraction, RAG, chunk-size experiment, Retention Copilot | done, all exact references matched |
| `src/validate.py` | 140 / 140 checks pass |
| Clean-state reproduction in a fresh folder with a fresh venv | done; all outputs byte-identical |
| README with the required sections, `requirements.txt`, `.gitignore`, git repo on `main` | done |

## Discrepancies found and resolved
- First Part B run had a train-set scaler mean of 22.63 (reference 22.65) and lower F1 scores. Cause: Part A sorted subscribers by ID, which changed the row order fed to `train_test_split`. Fix: keep the raw file order after de-duplication. After the fix every Part B reference matched.

## Decisions / assumptions
- Python 3.12.16 with the exact reference library versions.
- Embeddings: Chroma's `ONNXMiniLM_L6_V2` (allowed by the brief; avoids PyTorch). All similarity references reproduced.
- K = 4 chosen for segmentation; random forest selected by validation cost.
- Clean subscribers keep `closure_request_logged` and `next_cycle_recharge_inr` as columns (needed for the leakage experiment and as the Part C target); they are excluded from the churn feature list in `src/features.py`.

## Remaining (manual)
- Create a public GitHub repository, push branch `main`, submit the `/tree/main` link.
