# Tata Play Subscriber Retention & Support Copilot

## Overview

One repository that turns messy subscriber and recharge exports into a trusted SQLite database (Part A), predicts April-2026 churn with a leakage-free, cost-tuned model (Part B), segments subscribers and ranks revenue at risk (Part C), and adds a language-model support layer — ticket classifier, validated ticket extraction, a grounded policy assistant and a retention-brief writer (Part D). All data is synthetic, produced by the supplied `generate_data.py`; every language-model call goes through the supplied offline `mock_llm.py` (no key, no network, no cost). Both supplied files are committed unmodified.

| Folder / file | Contents |
|---|---|
| `generate_data.py`, `mock_llm.py` | supplied files, unmodified |
| `src/common.py` | shared paths and helpers |
| `src/features.py` | shared churn feature builder + explicit churn / spend feature lists (used by Part B and `copilot.py`) |
| `src/part_a.py`, `sql/queries.sql` | audit, cleaning, SQLite, the four queries |
| `src/part_b.py` | churn model |
| `src/part_c.py` | K-means segments, spend model, revenue at risk |
| `src/llm_client.py`, `src/part_d_client_demo.py` | chat client + demonstrations |
| `src/part_d_classify.py`, `src/part_d_extract.py` | prompt / few-shot classification, Pydantic extraction |
| `src/rag.py`, `src/part_d_rag.py` | chunking, Chroma retrieval, grounded answers, evaluation |
| `src/copilot.py` | `build_brief` Retention Copilot |
| `run_all.py` | runs every step in order (any OS) |
| `src/validate.py` | compares every result with the brief's reference checkpoints (140 checks) |
| `outputs/metrics/*.json` | machine-readable copy of every reported number |

Environment used: Python 3.12.16 on macOS (Apple Silicon), SQLite 3.54.1, with exactly the reference library versions: pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, joblib 1.6.0. Embeddings use **Chroma's built-in `ONNXMiniLM_L6_V2`** (the same all-MiniLM-L6-v2 model without PyTorch, as the brief allows), so sentence-transformers / PyTorch are not installed. The full set of pinned packages is in `requirements.txt` (`pip freeze`). With these versions **every reference checkpoint in the brief is reproduced** (`python src/validate.py` → `140 of 140 checks passed`).

## Reproduce

Run from the repository root (macOS / Linux; on Windows use `.venv\Scripts\activate`). The first run of step 11 downloads the ~80 MB embedding model once into `~/.cache/chroma`.

1. `python3.12 -m venv .venv`
2. `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python src/part_a.py`
6. `python src/part_b.py`
7. `python src/part_c.py`
8. `python src/part_d_client_demo.py`
9. `python src/part_d_classify.py`
10. `python src/part_d_extract.py`
11. `python src/part_d_rag.py`
12. `python src/copilot.py`
13. `python src/validate.py`

Step 4 prints exactly `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. Steps must run in order: each Part reads what the previous one wrote. Shortcut: after step 3, `python run_all.py` runs steps 4–13 in order and stops at the first failure.

**Windows (PowerShell or Command Prompt).** Install Python 3.12 from python.org, then replace step 1 with `py -3.12 -m venv .venv` and step 2 with `.venv\Scripts\activate`; every other command is the same (forward slashes in `src/part_a.py` work on Windows). If PowerShell refuses to run the activate script, first run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. `requirements.txt` skips `uvloop` on Windows, where it is not available. Random seeds are fixed everywhere (`random_state=42`, `mock_llm.reset()` before every run).

**Optional live model.** `llm_client.py` talks to the mock by default. Setting `LLM_MODE=live` and `LLM_API_KEY=<key>` (optionally `LLM_URL`) in the environment — e.g. from a `.env` file, which is git-ignored — makes the same `call_llm` use `requests.post` against the real OpenRouter-style endpoint. No key is in the code and no live call is needed for anything in this README.

## Part A

### Audit of the raw tables (task 2)

**subscribers.csv** — shape (2,415, 17)

| column | dtype | missing | % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.00 |
| city | string | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | string | 116 | 4.80 |
| auto_renew | string | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**recharges.csv** — shape (13,055, 6): recharge_id, subscriber_id, recharge_date, channel (str) and amount_inr, status (read as string); no missing values in any column (0 / 0.00% each).

| Figure | Result | Reference |
|---|---|---|
| subscribers rows / exact duplicate rows / distinct subscriber_id | 2,415 / 15 / 2,400 | same |
| blank age / age outside 10–100 / blank payment_mode | 99 / 6 / 116 | same |
| distinct raw city / auto_renew spellings | 22 / 6 | same |
| blank next_cycle_recharge_inr | 516 | same |
| recharges rows / exact duplicates / distinct recharge_id | 13,055 / 60 / 12,995 | same |
| amount_inr not a plain number / raw status spellings | 366 / 6 | same |
| recharge rows whose subscriber_id is not in subscribers.csv | 10 | same |

Raw spellings: city — `BENGALURU ` (trailing space), Bangalore, Bengaluru, bengaluru, Bombay, Mumbai, mumbai, Calcutta, Kolkata, kolkata, Madras, Chennai, chennai, Delhi, delhi, New Delhi, Hyd, Hyderabad, hyderabad, PUNE, Pune, pune; auto_renew — Yes, yes, Y, No, no, N; status — success, Success, SUCCESS, failed, FAILED, pending.

### Cleaning rules and how much each changed (tasks 3–4)

| Table | Rule | Values / rows changed |
|---|---|---|
| subscribers | drop exact duplicate rows (raw file order otherwise kept) | 15 rows removed → 2,400 |
| subscribers | city: trim, ignore case, map Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad | 892 values rewritten; 7 cities remain |
| subscribers | auto_renew: Y / yes → Yes, N / no → No | 695 values rewritten |
| subscribers | age outside 10–100 → missing | 6 values |
| recharges | drop exact duplicate rows | 60 rows removed |
| recharges | drop rows whose subscriber does not exist | 10 rows removed → 12,985 |
| recharges | lower-case (and trim) status | 5,099 values rewritten |
| recharges | amount_inr → number; text such as `INR 498` rebuilt as that subscriber's monthly_recharge_inr | 364 amounts rebuilt |
| recharges | recharge_date parsed as a date (`%Y-%m-%d`) | 12,985 dates parsed; stored as ISO text in SQLite |
| plans | copied unchanged | — |

**No missing value was filled in Part A.** 104 missing ages and 114 missing payment_mode stay missing (as do the blanks of next_cycle_recharge_inr for leavers). Imputation is learnt inside the Part B pipeline, *after* the train/validation/test split, so that no validation or test row can influence the fill values.

Clean results (all exact matches with the references):

| City | Mumbai | Delhi | Chennai | Bengaluru | Hyderabad | Pune | Kolkata |
|---|---|---|---|---|---|---|---|
| subscribers | 524 | 436 | 391 | 386 | 262 | 245 | 156 |

- auto_renew: No 1,355 / Yes 1,045; missing age 104; missing payment_mode 114; churned 514 (21.42%).
- recharge status: success 11,442, failed 1,422, pending 121; total successful recharge amount **INR 6,457,573**.
- Written: `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, and `data/tataplay.db` with tables subscribers (2,400), recharges (12,985), plans (6).

### SQL queries (task 5, `sql/queries.sql`, run from `src/part_a.py`; successful recharges only)

**Q1 — revenue by plan** (INNER JOIN recharges → subscribers → plans)

| plan_name | SUM amount_inr | AVG amount_inr | distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

pandas check: `groupby("plan_name")` on the merged successful recharges gives Premium sum 1,471,199, mean 860.35, 339 distinct subscribers — identical (asserted in code).

**Q2 — never successfully recharged** (LEFT JOIN with the success filter in the ON clause, keep `recharge_id IS NULL`): **76 subscribers, 68 of them with tenure_months = 0.** An INNER JOIN keeps only subscribers that have at least one matching successful recharge row, so these 76 would simply vanish from the result without any error. Because they are exactly the newest and most fragile accounts, hiding them would bias every revenue or churn figure built on the join.

**Q3 — ranking within a city** (RANK, DENSE_RANK, ROW_NUMBER over `PARTITION BY city ORDER BY total DESC`, ROW_NUMBER ties broken by subscriber_id)

| City | Bengaluru | Chennai | Delhi | Hyderabad | Kolkata | Mumbai | Pune |
|---|---|---|---|---|---|---|---|
| subscribers with RANK() = 1 | 10 | 10 | 5 | 5 | 2 | 6 | 4 |
| subscribers with ROW_NUMBER() = 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |

Kolkata, first four rows:

| subscriber_id | total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender(s) per city" use `RANK() = 1` (or DENSE_RANK, which agrees at rank 1): it returns every subscriber tied for the highest total, whereas ROW_NUMBER() = 1 arbitrarily keeps one of the tied subscribers and silently drops the others (e.g. TP00917 in Kolkata). (DENSE_RANK is only wrong for "top N" lists, where it lets more than N subscribers in after ties.)

**Q4 — running total for TP00010** (`SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id)`)

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

5 rows, ending at 2,490 (reference: 5 rows, 2,490).

## Part B

### Framing (task 1)

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Whether to give a subscriber a retention offer before April 2026 |
| Who acts and what do they do differently? | The retention desk calls flagged subscribers with an offer; unflagged subscribers get no outreach |
| Exact target column | `churned` (1 = cancelled in April 2026) |
| Number, category or absent? | A category (binary classification) |
| What does a wrong prediction cost? | Missed churner (false negative): INR 1,200 lost revenue; needless offer (false positive): INR 300 |

Class balance: **514 of 2,400 churned (21.42%)** — matches the reference.

### Modelling table, split and leakage (task 2)

- Recharge features from clean recharges dated on or before 2026-03-31 (`src/features.py`): `n_success_6m`, `n_failed_6m` (0 when a subscriber has no rows), `recency_days` = days from 2026-03-31 to the last successful recharge — **missing for 76 subscribers** (reference 76).
- Features: 12 numeric (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days) and 4 categorical (city, plan_id, payment_mode, auto_renew).
- Split: test 20% (`stratify=y, random_state=42`), then train/validation 75/25 of the rest (`stratify, random_state=42`).

| Set | Rows | Churners | Purpose |
|---|---|---|---|
| train | 1,440 | 308 | fit every preprocessing step and model, and the cross-validation folds |
| validation | 480 | 103 | compare models, sweep depth, run the leakage experiment, choose the threshold and the model |
| test | 480 | 103 | used once, at the very end, with everything already fixed |

The test set may be used only after the model and threshold have been chosen, exactly once, to estimate future performance.

**Leakage.** By the data dictionary, `closure_request_logged` is recorded while the subscriber is already leaving (inside the label window) and `next_cycle_recharge_inr` is known only after the next cycle completes — neither exists on 2026-03-31, so both are excluded from every churn model (the saved model's input columns are asserted in `validate.py`). Experiment, `RandomForestClassifier(n_estimators=100, random_state=42)` on the validation set (next_cycle_recharge_inr numeric with blanks left missing for the median imputer, closure_request_logged categorical):

| Features | Accuracy | Churn F1 | Reference |
|---|---|---|---|
| with the two leakage columns | 0.983 | 0.961 | 0.983 / 0.961 |
| without | 0.823 | 0.509 | ≈0.82 / ≈0.51 |

The leaky score is not a model you could ship: on 31 March, when the prediction must be made, nobody has logged a closure request or observed next month's recharge yet, so those inputs would simply be absent. The model would have learnt to read the answer off the label window, and its 0.96 F1 would collapse to nothing in production.

### Preprocessing without leakage (task 3)

One `ColumnTransformer`: numeric → `SimpleImputer(median)` → `StandardScaler`; categorical → `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`, fitted on the 1,440 training rows only and embedded in every model `Pipeline`.

| Statistic | Result | Reference |
|---|---|---|
| output columns | 31 | 31 |
| median age learnt by the imputer | 38.0 | 38.0 |
| scaler mean of tenure_months (train) vs full-data mean | 22.65 vs 22.46 | 22.65 vs 22.46 |
| missing values after transform (train, validation and test) | 0 (asserted in code) | 0 |

The two means differ because the scaler only sees the 1,440 training rows, a sample of the 2,400 — it is deliberately blind to validation and test rows.

### Baseline, simple models and overfitting (task 4, validation set)

| Model | Train acc. | Val. accuracy | Precision | Recall | Churn F1 | Reference |
|---|---|---|---|---|---|---|
| Majority class ("stays") | – | 0.785 | – | 0 | 0.000 | 0.785 / 0 |
| LogisticRegression(max_iter=1000) | – | 0.833 | 0.646 | 0.495 | 0.560 | 0.833 / 0.646 / 0.495 / 0.560 |
| DecisionTree (unrestricted) | 1.000 | – | – | – | 0.459 | 1.000 / ≈0.46 |
| RandomForest (100 trees) | 1.000 | – | – | – | 0.509 | 1.000 / ≈0.51 |

Decision-tree depth sweep:

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| validation F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | **0.545** | 0.502 | 0.489 | 0.461 | 0.440 |

Best depth 6 (F1 0.545), falling to 0.440 at depth 10 — as in the reference. The widening gap between rising training accuracy and falling validation F1 shows the deeper trees memorising noise in the 1,440 training rows rather than learning patterns that carry over. A greedy tree keeps choosing whichever split purifies the current node most, with no look-ahead or penalty, so with enough depth it carves out tiny leaves for individual subscribers until it fits the training data perfectly.

### Cross-validated tuning (task 5)

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`, training rows only.

| Model | Grid | Combinations / fits | Best parameters | CV F1 mean ± std | Reference |
|---|---|---|---|---|---|
| Logistic regression | C ∈ {0.01, 0.1, 1, 10, 100} | 5 / 25 | C = 100 | 0.507 ± 0.035 | C=100, 0.507 (0.035) |
| Random forest | n_estimators {50,100,150} × max_depth {3,4,5,6,8} × max_features {3,4,5} | **45 / 225** | max_depth 8, max_features 5, n_estimators 100 | 0.434 ± 0.060 | same, 0.434 (0.060) |

Logistic-regression CV F1 by C: 0.01 → 0.415, 0.1 → 0.500, 1 → 0.503, 10 → 0.505, 100 → 0.507 (every C ≥ 0.1 within 0.01 of the best). Logistic regression is the more consistent model across folds (std 0.035 vs 0.060): its score depends less on which 288 subscribers happen to land in a fold, which makes its expected performance on next month's subscribers more trustworthy.

### Cost-based threshold, then one test evaluation (task 6)

Thresholds 0.10–0.90 in steps of 0.05 on validation probabilities; cost = 1,200 × FN + 300 × FP.

| Threshold | 0.10 | 0.15 | 0.20 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 |
|---|---|---|---|---|---|---|---|---|---|
| RF val. cost (INR) | 75,000 | 63,900 | 55,800 | 56,400 | **51,900** | 57,300 | 57,900 | 66,000 | 75,600 |
| LR val. cost (INR) | 65,400 | 61,200 | **56,400** | 60,600 | 61,500 | 62,400 | 63,900 | 66,600 | 72,300 |

(above 0.50 both curves only rise, up to RF 123,600 / LR 109,200 at 0.90.) Cheapest: random forest **0.30 (INR 51,900)**, logistic regression **0.20 (INR 56,400)** — identical to the reference.

Only then, the test set, once:

| Model (threshold) | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| **Random forest (0.30) — selected** | 311 | 66 | 29 | 74 | 0.529 | 0.718 | 0.609 | **54,600** |
| Logistic regression (0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| No action (everyone stays) | – | – | 103 | 0 | – | 0 | – | 123,600 |
| Offer everybody | 0 | 377 | 0 | 103 | – | 1 | – | 113,100 |

All counts and costs equal the reference. **Selected model: the tuned random forest**, chosen because it has the lower *validation* cost (51,900 vs 56,400) — the test result was not used for the choice, even though logistic regression happens to be INR 3,600 cheaper on test. Both models are close (they differ by about 1% of the no-action cost), so the decision rests on the pre-registered rule rather than on test noise. The forest captures interactions such as "many support calls *and* no auto-renew" without hand-made features, but it is harder to explain: the desk gets feature importances, not signed effects. The logistic regression is easier to explain line by line and is the natural back-up or explanation aid; we present its coefficients alongside the forest's importances so the desk understands *why* a subscriber is flagged. Bars for the selected model: cost INR 54,600 = **44.2%** of no action (≤ 60% required), recall **0.718** (≥ 0.55), F1 **0.609** (≥ 0.50) — all met.

### Explain, persist and score (task 7)

Random-forest importances (top 5): support_calls_90d **0.198**, recency_days **0.090**, tenure_months **0.082**, n_success_6m 0.079, hd_hours_per_week 0.067 (reference ≈0.20 / 0.09 / 0.08).

| Logistic-regression coefficient (C=100, standardised) | Sign | Business reading |
|---|---|---|
| support_calls_90d +1.075 | + | Each extra support call in 90 days sharply raises churn risk — unresolved problems drive people away |
| tenure_months −0.511 | − | Long-standing subscribers are less likely to leave; the first months are the danger zone |
| n_failed_6m +0.211 | + | Failed recharges signal payment friction that often ends in cancellation |
| recency_days +0.273 | + | The longer since the last successful recharge, the more the subscriber has already drifted away |
| auto_renew_Yes −1.324 / auto_renew_No +0.289 | − / + | Auto-renew on is protective; getting a subscriber onto auto-renew is a retention lever |

(Reference signs: support_calls +1.07, tenure −0.51, n_failed +0.21 — matched.)

- The selected pipeline is saved with `joblib.dump` to `outputs/churn_model.joblib`; reloaded with `joblib.load`, it reproduces the original 480 test probabilities and threshold predictions **exactly** (`np.array_equal`, asserted).
- `outputs/test_scores.csv`: 480 rows, columns subscriber_id, churn_probability, churned.
- **No imputer, scaler, encoder or threshold search saw test rows.** Order of use: (1) split once; (2) fit preprocessing + models on train; GridSearchCV folds drawn only from train; (3) compare models, sweep depth, run the leakage experiment, choose thresholds and the model on validation; (4) apply the two fixed models with their fixed thresholds to test once; (5) save the selected model and write the test scores.

## Part C

### K-means (task 1)

Features tenure_months, hours_watched_per_week, monthly_recharge_inr of all 2,400 subscribers, `StandardScaler`, `KMeans(n_init=10, random_state=42)`.

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| inertia | 3728.2 | 2813.0 | 2193.9 | 1781.1 | 1502.5 | 1292.8 | 1191.4 |
| silhouette | 0.420 | 0.346 | 0.340 | 0.343 | 0.344 | 0.364 | 0.336 |

All values equal the reference. Inertia drops by 915 from K=2→3 and 619 from 3→4, then only 413, 279, 210, 102: the elbow is around K=4. Silhouette is flat (0.340–0.346) for K=3–6, so it does not separate them; **K = 4** is chosen because it sits at the elbow and gives four segments that map onto clearly different business groups (premium bingers, new joiners, budget and established families). K=8 always has lower inertia than K=2 because more centroids can only bring every point closer to its nearest centre (inertia never rises as K grows). K=2 has the best silhouette because the data splits most cleanly into "new joiners" versus "established" subscribers, but that split is too coarse to act on. Inertia always favours more clusters and silhouette here favours the coarsest split, so neither alone picks K — business interpretability has to decide among the reasonable options.

### Profile, names and assignment (task 2, K = 4)

| segment_id | Name | Size | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Flag | Recommended action |
|---|---|---|---|---|---|---|---|---|
| 0 | Budget Light Viewers | 593 | 23.6 | 7.1 | 301 | 22.4% | | Value packs and cheaper-plan nudges rather than losing them |
| 1 | Established Family Viewers | 543 | 34.2 | 22.2 | 560 | 13.4% | | Cross-sell add-on packs and HD upgrades; low-touch retention |
| 2 | Premium Bingers | 480 | 34.2 | 33.6 | 942 | 10.6% | **Premium** | Priority service, early HD/sports upgrades, loyalty perks |
| 3 | New Joiners At-Risk | 784 | 6.3 | 14.9 | 514 | 32.8% | **At-Risk** | Onboarding calls, auto-renew setup, early-tenure offers |

Matches the reference (sizes 593 / 543 / 480 / 784; 784-segment tenure ≈6.3, churn ≈33%; 480-segment recharge ≈INR 942, churn ≈11%). The churn label was used only to describe the segments, never to build them. Cluster numbers are arbitrary labels with no order — segment 3 is not "more" than segment 0, and a different seed could renumber them.

**New subscriber by hand** (tenure 4, 15 h/week, INR 520): scaled with the fitted scaler → (−1.206, −0.323, −0.143). Euclidean distances to the centroids: segment 0 1.708, segment 1 2.094, segment 2 3.117, **segment 3 (New Joiners At-Risk) 0.153**. The nearest centroid is the At-Risk segment, and `kmeans.predict` returns 3 as well — they agree (reference: At-Risk at ≈0.15, next ≈1.7). `outputs/segments.csv`: 2,400 rows, subscriber_id, segment_id, segment_name.

### Collinearity and the spend model (task 3)

Correlation matrix of viewing features:

| | hours | HD | sports | channels |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with |r| > 0.9: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927, HD–channels 0.921 (sports–channels 0.891 is just below) — as in the reference.

**Spend model.** Target `next_cycle_recharge_inr` (allowed here; never a churn feature), non-churners only (1,886), seven features (monthly_recharge_inr, tenure_months, hours, HD, sports, channels, support_calls_90d); `train_test_split(test_size=0.2, random_state=42)` → **1,508 train / 378 test**. Each pipeline = StandardScaler + model; alphas tuned with `GridSearchCV(cv=5, scoring="r2")` over {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}.

| Model | Best alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---|---|---|---|---|
| LinearRegression | – | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso(max_iter=10000) | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

(Reference: R² ≈0.993, MAE ≈20, RMSE ≈25, Ridge α 0.01, Lasso α 0.1.) Coefficients on standardised features:

| Feature | Linear | Ridge | Lasso |
|---|---|---|---|
| monthly_recharge_inr | 269.90 | 269.90 | 269.60 |
| tenure_months | 0.008 | 0.008 | **0** |
| hours_watched_per_week | −5.19 | −5.18 | **0** |
| hd_hours_per_week | 33.83 | 33.83 | 30.98 |
| sports_hours_per_week | 25.16 | 25.16 | 23.87 |
| channels_watched | 0.98 | 0.98 | **0** |
| support_calls_90d | −1.03 | −1.03 | −0.93 |

The current monthly recharge dominates next-cycle spend (about INR 270 per standard deviation), with HD and sports viewing adding usage-based extras. **Lasso sets tenure_months, hours_watched_per_week and channels_watched exactly to zero** (reference: same three). Hours and channels are almost perfectly predicted by HD and sports hours (r 0.92–0.98), so once Lasso keeps HD and sports, the redundant columns add almost no extra fit. The L1 penalty charges the same price for every unit of coefficient, so it pays to concentrate the weight on one of a group of correlated features and drop the others to zero, while tenure simply has no effect on spend.

**Stability** — coefficient of hours_watched_per_week over five 80% subsamples of the training rows (`random_state=0..4`):

| Pipeline | Coefficients | Population std (ddof=0) | Sample std (ddof=1) |
|---|---|---|---|
| StandardScaler + LinearRegression | −5.73, −1.71, −4.84, −7.74, −4.73 | **1.945** | 2.175 |
| StandardScaler + Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | **0.896** | 1.001 |

(Reference ≈1.95 vs ≈0.90 with ddof=0.) The Ridge coefficient is less than half as variable. With correlated features, ordinary least squares can trade weight freely between hours, HD, sports and channels, so an individual coefficient (even its sign: −5 here, although more viewing clearly means more spend) changes with the sample and should not be read as a causal effect. Ridge shrinks and shares weight across the correlated group, giving steadier — though deliberately biased — coefficients; only the group's combined effect is trustworthy.

### Revenue at risk (task 4)

For the 480 Part B test subscribers: predicted next recharge from the best Ridge pipeline (α 0.01) for everyone, `revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`. Top 15 (`outputs/retention_priority.csv`):

| subscriber_id | churn prob. | predicted next recharge (INR) | revenue at risk (INR) | segment | churned |
|---|---|---|---|---|---|
| TP00798 | 0.828 | 973.56 | 805.91 | Premium Bingers | 1 |
| TP02346 | 0.729 | 1,012.07 | 737.67 | Premium Bingers | 1 |
| TP02228 | 0.585 | 1,194.10 | 698.21 | Premium Bingers | 1 |
| TP00923 | 0.525 | 1,298.76 | 681.43 | Premium Bingers | 1 |
| TP00986 | 0.704 | 908.66 | 639.42 | New Joiners At-Risk | 1 |
| TP00061 | 0.685 | 866.39 | 593.16 | New Joiners At-Risk | 1 |
| TP00453 | 0.570 | 1,037.07 | 590.93 | New Joiners At-Risk | 1 |
| TP01620 | 0.648 | 893.39 | 578.53 | New Joiners At-Risk | 1 |
| TP00188 | 0.647 | 784.09 | 507.38 | Established Family Viewers | 1 |
| TP01548 | 0.367 | 1,320.75 | 484.83 | Premium Bingers | 0 |
| TP02317 | 0.432 | 1,116.05 | 482.49 | Premium Bingers | 1 |
| TP01015 | 0.398 | 1,195.13 | 476.12 | Premium Bingers | 0 |
| TP00834 | 0.653 | 726.82 | 474.83 | New Joiners At-Risk | 1 |
| TP02113 | 0.757 | 621.59 | 470.50 | Established Family Viewers | 1 |
| TP00789 | 0.438 | 1,069.05 | 468.49 | Premium Bingers | 0 |

Sum of revenue at risk for the 15: **INR 8,689.90**; **12 of the 15 actually churned** (reference with the random forest: 12; required ≥ 9; base rate 21%). This list is built from test-set subscribers whose April outcome is already known, so it illustrates the method retrospectively and is not a forward-looking evaluation; in production the same scoring would run on current subscribers whose outcome is unknown.

## Part D

### Reliable client (task 1, `src/llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` builds `Authorization: Bearer …` and `Content-Type` headers and the payload (model `openai/gpt-4o-mini`, messages, temperature, max_tokens), posts to `mock_llm.post(mock_llm.URL, …)` by default, returns the text only on 200, retries **only 429**, at most 3 times, waiting `BASE_DELAY × 2**n` (BASE_DELAY = 0.05 s, n = 0, 1, 2), raises a clear `LLMError` without retry on 400 / 401 / 404, and prints a note when `finish_reason == "length"`. `LLM_MODE=live` switches the same function to `requests.post` with the key from `LLM_API_KEY` (see Reproduce). Every function has a docstring. Demonstrations (`mock_llm.reset()` before each):

| Demo | Result | Reference |
|---|---|---|
| (a) no Authorization header / wrong URL | `LLMError` HTTP **401** "Missing or invalid Authorization header" / HTTP **404** "Not Found", no retry | 401 / 404 |
| (b) `max_tokens=3` | finish_reason **"length"**, text "I am" | "length" |
| (c) "What is my name?" alone / after "My name is Asha." + assistant reply | "I do not know your name." / "Your name is Asha." | same |
| (d) 30 calls after a reset | **3** rate-limited responses recovered, **33** posts in total | 3 / 33 |

The model is stateless: it only "remembers" what is resent in the same messages list.

### Prompt design and few-shot classification (task 2)

Chain: `ChatPromptTemplate.from_messages([system, ("human", "{ticket}")]) | llm_from_prompt | StrOutputParser()`, where `llm_from_prompt` converts `.to_messages()` (types system / human / ai) to role dictionaries and calls `call_llm`. 146 readable tickets (4 `...` tickets dropped), `mock_llm.reset()` before each run.

- weak: `TICKET CLASSIFIER. Classify the ticket.`
- strong zero-shot: marker, role (support-desk triage assistant), task, the four allowed labels, "Respond with only the label", "Do not create new labels".
- few-shot: strong prompt + the 13 examples as `Ticket: <text>` newline `Label: <label>`.

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered | Reference |
|---|---|---|---|---|---|
| weak | 0 / 146 | 0 | 0.00% | 18 | 0 valid |
| strong zero-shot | 146 / 146 | 123 | 84.25% | 18 | 146 / 123 / 84.25% |
| few-shot | 146 / 146 | 142 | 97.26% | 18 | 146 / 142 / 97.26% |

The weak prompt returns sentences such as "This looks like a cancellation ticket because the customer mentions cancel.", which are not usable labels. `outputs/ticket_classification.csv` has ticket_id, true_category, zero_shot, few_shot.

Tickets few-shot still gets wrong:

| ticket_id | text | true | predicted |
|---|---|---|---|
| T0041 | …My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | …I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | …I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

All four mention **two intents** — the real request plus a second topic mentioned in passing or negated. To fix them, add few-shot examples of exactly this mixed pattern labelled by the main request, and tell the model to label the customer's requested action and ignore topics that are negated or given only as background. Chain-of-thought (asking the model to reason before answering) is worth its extra tokens when a decision requires several steps — weighing two intents, reading a negation, applying a policy rule. Here 97% of tickets are single-intent and the few-shot prompt already handles them, so paying for reasoning tokens on every one of thousands of tickets would cost far more than the four errors it might fix.

### Validated structured extraction (task 3)

`TicketRecord`: subscriber_id `Optional[str]`, category `Literal["billing","signal","plan_change","cancellation","other"]`, urgency `int = Field(ge=1, le=5)`, wants_refund `bool`. Hand-made inputs:

| Input | Pydantic result |
|---|---|
| urgency = "3" (string) | converted to int 3 |
| urgency = 9 | ValidationError, field `urgency`, type `less_than_equal` |
| category = "refund" | ValidationError, field `category`, type `literal_error` |

Chain: system message starting `TICKET EXTRACTOR` with `parser.get_format_instructions()` inserted via `.partial(...)`, human message = exactly the ticket text, then the LLM function, then `PydanticOutputParser(pydantic_object=TicketRecord)`. On `OutputParserException` the pipeline retries up to 2 times, appending the bad reply as an assistant message and a user message starting `VALIDATION ERROR:` + the error; still failing → status `manual_review`, run continues. All 150 tickets in file order after `mock_llm.reset()`; `outputs/ticket_extractions.jsonl` holds ticket_id, status, attempts, record (or null).

| Outcome | Count | Reference |
|---|---|---|
| valid on first attempt | 118 | 118 |
| valid after one retry | 28 | 28 |
| manual_review (T0018, T0059, T0104, T0141 — the four `...` tickets) | 4 | 4 |
| first-attempt failures — not valid JSON | 16 (12 chatty prose with single-quoted JSON, 4 unreadable tickets) | 16 (12 + 4) |
| first-attempt failures — valid JSON breaking the schema | 16 (6 urgency 7, 10 category outside the list) | 16 (6 + 10) |
| rate-limited responses recovered | 23 | 23 |
| valid records with wants_refund true / null subscriber_id | 31 / 75 of 146 | 31 / 75 |

In production, manual_review tickets would go to a human queue with the original text and the failed replies attached, keep their SLA clock running, and be counted on a dashboard; a rising manual-review rate would trigger a prompt or schema review. The unreadable ones would trigger an automatic reply asking the customer to describe the problem again.

### Retrieval-augmented policy assistant (task 4)

(a) `chunk_text(text, size=400, overlap=60)`: starts every 340 characters while `start + overlap < len(text)` → **13 chunks** (cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2) — exact match.

(b) `chromadb.Client()` (in memory), collection with `configuration={"hnsw": {"space": "cosine"}}`, embedding function **`embedding_functions.ONNXMiniLM_L6_V2()`** (the brief's no-PyTorch alternative), ids `<file>::<n>`, metadata {source, chunk}. `retrieve(query, k=3)` returns source, similarity (= 1 − cosine distance) and text.

(c) Retrieval on `policy_eval.csv`:

| Measure | Result | Reference |
|---|---|---|
| correct file in top 3 (12 answerable) | 12 / 12 | 12 / 12 |
| correct top-1 file | 12 / 12 | 12 / 12 |
| top-1 similarity, answerable | 0.334 – 0.637 (mean 0.514) | 0.334 – 0.637 (≈0.51) |
| top-1 similarity, unanswerable (cricket, recipe, student discount, roaming) | 0.069, −0.047, 0.295, 0.304 | same |
| keyword baseline top-1 correct | 9 / 12 | 9 / 12 |

The keyword baseline missed "top-up money was deducted…" (recharge policy uses "debited"/"recharge"), "automatic payment does not go through" ("auto-renew failures") and "switch to a cheaper pack" ("downgrade"). Meaning-based search maps paraphrases such as top-up → recharge, cheaper pack → downgrade or automatic payment → auto-renew onto the same region of embedding space, while keyword overlap needs the exact words and is easily pulled toward a file that merely shares generic words with the question. The closest unanswerable question is "Is international roaming available on the mobile app?" (0.304), followed by "Does the company offer a student discount?" (0.295): they use in-domain words (app, plan, discount, offer) that genuinely occur in the policies, so they look like policy questions even though no policy answers them.

(d) Rejection threshold = midpoint of 0.334 (lowest answerable) and 0.304 (highest unanswerable) = **0.319**. The margin is thin: the window between the two ranges is only **0.030** wide, so a different embedding build or a reworded question could flip a borderline case (the "freezing picture" question at 0.334 and the roaming question at 0.304); with this build nothing flipped. `answer(question)` returns exactly `I don't have enough information to answer that.` below the threshold without calling the model; otherwise it sends a `POLICY ASSISTANT` system message telling the model to answer using only the context below (and to say it lacks information otherwise) and a user message `CONTEXT:` + three `[<file>]` chunks separated by blank lines + `QUESTION:` + the question.

| Result | Count | Reference |
|---|---|---|
| grounded answers containing the expected fact | 12 / 12 | 12 / 12 |
| unanswerable questions given the exact fallback | 4 / 4 | 4 / 4 |
| ungrounded prompt (`POLICY ASSISTANT. Answer the question.`) | all 16 get the same invented answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." | same |

Facts are checked after collapsing whitespace, since a chunk boundary can leave stray line breaks or a duplicated fragment (e.g. the cash-refund answer repeats "…within 10 working" across the overlap). `outputs/rag_eval.csv` has question, expected_file, top1_source, top1_similarity, hit_at_3, grounded_answer, ungrounded_answer. The ungrounded run shows why grounding matters: without the instruction to use only the context, the model invents a confident, wrong policy for every question, including the four it should refuse.

(e) Chunk size 200 / overlap 30 (same threshold, 12 answerable questions):

| Setting | Chunks | Expected fact in top-3 chunks | Grounded answers with the fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 / 12 | 12 / 12 |
| 200 / 30 | **25** | **11 / 12** | **8 / 12** |

(Reference: 25 / 11 / 8.) Lost with small chunks: "twice" (auto-renew retry sentence not retrieved → fallback), "10 working days", "next billing cycle" and "15 percent" (sentences cut in half, so the mock picked a fragment from another chunk). Smaller chunks cut sentences in the middle, so a fact and the words that make it match the question end up in different chunks; each chunk also carries less context, so the embedding of a fragment matches the question less reliably and the right sentence can drop out of the top 3.

### The Retention Copilot (task 5, `src/copilot.py`)

`build_brief(subscriber_id)`: (i) reads the subscriber, its recharges and `n_failed_6m` (`COALESCE(SUM(...), 0)`) from `data/tataplay.db` with SQL, converts SQLite `None` to NaN, and rebuilds the feature row with `features.build_feature_table` (the same function as Part B); (ii) takes churn_probability from `test_scores.csv`, re-scores with `outputs/churn_model.joblib` and asserts agreement to 4 decimals (all 15 agree), risk band High ≥ 0.40, Medium ≥ 0.20, else Low; (iii) reads the segment from `segments.csv`; (iv) retrieves 3 chunks for `retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges`; (v) calls the model with a `RETENTION BRIEF` system message (one JSON object only, use only the policy context) and a `FACTS:` / `POLICY CONTEXT:` user message with integer tenure and failures; (vi) validates with Pydantic `RetentionBrief` (same parse-and-retry as task 3) and checks that subscriber_id and risk_band equal what was sent, policy_source is a real policy file, and the action follows the policy rule. Output: `outputs/retention_briefs.jsonl`.

| subscriber_id | prob. | band | tenure | failed 6m | segment | recommended action |
|---|---|---|---|---|---|---|
| TP00798 | 0.828 | High | 13 | 3 | Premium Bingers | auto-renew setup call + 7-day grace |
| TP02346 | 0.729 | High | 52 | 4 | Premium Bingers | auto-renew setup call + 7-day grace |
| TP02228 | 0.585 | High | 22 | 1 | Premium Bingers | loyalty discount 15% |
| TP00923 | 0.525 | High | 46 | 1 | Premium Bingers | loyalty discount 15% |
| TP00986 | 0.704 | High | 0 | 0 | New Joiners At-Risk | free add-on pack 2 months |
| TP00061 | 0.685 | High | 0 | 0 | New Joiners At-Risk | free add-on pack 2 months |
| TP00453 | 0.570 | High | 6 | 1 | New Joiners At-Risk | free add-on pack 2 months |
| TP01620 | 0.648 | High | 5 | 1 | New Joiners At-Risk | free add-on pack 2 months |
| TP00188 | 0.647 | High | 38 | 3 | Established Family Viewers | auto-renew setup call + 7-day grace |
| TP01548 | 0.367 | Medium | 34 | 2 | Premium Bingers | no retention offer |
| TP02317 | 0.432 | High | 34 | 2 | Premium Bingers | loyalty discount 15% |
| TP01015 | 0.398 | Medium | 16 | 2 | Premium Bingers | no retention offer |
| TP00834 | 0.653 | High | 10 | 2 | New Joiners At-Risk | free add-on pack 2 months |
| TP02113 | 0.757 | High | 50 | 3 | Established Family Viewers | auto-renew setup call + 7-day grace |
| TP00789 | 0.438 | High | 50 | 0 | Premium Bingers | loyalty discount 15% |

- **15 / 15 briefs valid** (all on the first attempt) and consistent; every brief cites `retention_offers_policy.txt`; 1 rate limit recovered.
- Per risk band: **High 13, Medium 2** (TP01015 sits at 0.398, just under the 0.40 cut-off).
- Per action: "Offer a free add-on pack for 2 months." 5; "Offer an auto-renew setup call and a 7 day grace extension." 4; "Offer a loyalty discount of 15 percent on the next three recharges." 4; "No retention offer applies; keep monitoring the account." 2 — identical to the reference.

Rule verified from `retention_offers_policy.txt` (checked independently in code for every brief):

| Condition | Offer | Briefs |
|---|---|---|
| High and ≥ 3 failed recharges in 6 months | auto-renew setup call and 7-day grace extension | 4 |
| otherwise High and tenure ≥ 12 months | loyalty discount of 15 percent on the next three recharges | 4 |
| otherwise High (tenure < 12) | free add-on pack for 2 months | 5 |
| Medium or Low | no retention offer (offers are only for High risk or closure requests) | 2 |

## Limitations and Next Steps

1. **Synthetic data.** All subscribers, tickets and policies are generated by one script with known formulas; real exports would have messier joins, drift and causes of churn the generator does not contain. Next: rerun the same pipeline on a real anonymised extract and re-audit.
2. **A single time window.** The model is trained and tested on one observation window (Oct 2025–Mar 2026 → April). A random split of one month says nothing about how the model ages. Next: backtest across several monthly snapshots (train on earlier months, test on later ones) and monitor drift.
3. **Deterministic mock instead of a real model.** The classifier, extractor, policy assistant and brief writer were validated against `mock_llm.py`, which follows simple keyword rules; a real model would make different, less predictable errors. Next: switch `LLM_MODE=live` on a held-out set and repeat every Part D evaluation, with logging of cost and latency.
4. **Retrospective priority list.** The revenue-at-risk list uses test subscribers whose outcome is already known, so "12 of 15 churned" is an illustration, not a forward-looking result; it also ignores whether an offer would actually change the outcome. Next: score live subscribers and measure the effect of offers with a holdout (uplift) experiment.
5. **Thin retrieval-threshold margin.** The rejection threshold (0.319) sits in a 0.03-wide gap between answerable and unanswerable similarities, chosen on the same 16 questions it is evaluated on. Next: a larger labelled question set, a separate calibration split, and possibly a re-ranker.
6. **Cost model and threshold.** The INR 1,200 / 300 costs are fixed assumptions and the validation cost curve is flat around the optimum (0.20–0.30 within INR 4,500), so the chosen threshold is not precise. Next: agree costs with finance and re-tune when offer prices change.
7. **Model explainability.** The selected random forest gives importances, not signed per-subscriber reasons. Next: add per-subscriber explanations (e.g. the logistic-regression contributions) to each retention brief.
