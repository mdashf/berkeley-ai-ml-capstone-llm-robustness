# Perturbation-Aware Evaluation and Ranking Stability of Large Language Models
### Capstone Final Report (Capstone Project 24.1)

**Author:** Manmohan Dash

**Version:** 2.0 (revised). The original graded submission is preserved as release [v1.0-graded](https://github.com/mdashf/berkeley-ai-ml-capstone-llm-robustness/releases/tag/v1.0-graded).

**Notebook:** [notebooks/M24_Capstone_FINAL.ipynb](notebooks/M24_Capstone_FINAL.ipynb) (executed; every table and figure below is produced by this notebook from the frozen data). A non-technical summary for decision-makers is in [docs/Nontechnical_Report.pdf](docs/Nontechnical_Report.pdf).

---

## Executive summary

Organisations often pick a large language model (LLM) from one leaderboard score measured with one prompt wording. This project tests whether that is safe: I asked four LLMs 100 questions, each written five meaning-preserving ways, and scored all 2,000 intended responses end to end (a missing or unreadable answer counts as a failure).

**The answer at this scale is no detectable effect.** The models score 95.6–97.8% overall. The observed accuracies and the order of the models shift between prompt versions, but **all 16 paired condition effects and all 30 pairwise model gaps have 95% confidence intervals that include zero**: none of the apparent ranking changes can be told apart from sampling noise. A supervised model that tries to predict failures before a response is seen performs **no better than chance** (logistic regression: balanced accuracy 0.42, ROC-AUC 0.44). Both are negative results. They do not show that wording never matters; they show that these questions are too easy, and this sample too small, to detect it. The recommendation is to test candidate models on one's own prompts, with confidence intervals, and to repeat this study on harder items.

## Rationale

A model chosen because it ranks first on a benchmark is expected to stay first when real users phrase requests differently. If small, meaning-preserving changes to a prompt reorder the models, the leaderboard is a weak basis for procurement or deployment; if they do not, the leaderboard can be trusted more. Either answer is useful, provided its uncertainty is stated.

## Research question

1. When the same questions are asked with small, meaning-preserving changes to the prompt, does LLM accuracy change, and does the ranking of the models change?
2. Can we predict, before a response is seen, which responses will fail?

## Data sources

* **Questions:** 100 distinct questions in two blocks of 50; each block has 25 ARC-Challenge items (multiple choice) and 25 GSM8K items (grade-school maths). Questions were frozen before any model was queried.
* **Conditions (5):** `baseline`, `paraphrase` (checked for equivalence), `formatting`, `instruction_position`, `irrelevant_context`.
* **Models (4):** Gemini 3.5 Flash Lite, Qwen 3.8-27B, GPT-OSS-20B, GPT-OSS-120B, called through their hosted APIs.
* **Dataset:** [data/M24_AB_2000_ANALYTICAL_GRID.csv](data/M24_AB_2000_ANALYTICAL_GRID.csv) — 2,000 rows (100 questions × 5 conditions × 4 models) with prompt, raw response, acquisition status, parse status, parsed answer, reference answer and outcome. Checksums of the source releases are in [provenance/](provenance/).
* **Collection and scoring code:** [scripts/collect_responses.py](scripts/collect_responses.py) sends the frozen prompts to the model endpoints (API keys from environment variables only); [scripts/scoring.py](scripts/scoring.py) extracts and scores the final answer; [scripts/check_scoring.py](scripts/check_scoring.py) confirms it reproduces all 2,000 stored outcomes.

## Methodology

1. **Data cleaning and integrity.** Design balance (50 questions per model × condition × block), unique observations, the same prompt text sent to every model, empty fields explained, and every stored outcome recomputed from the raw response. Five intended responses are unresolved (3 Qwen requests never answered, 2 Gemini responses with no readable answer); they are kept and counted as failures.
2. **Exploratory analysis.** Accuracy by block, model, condition and benchmark; completeness (acquired → parsed → correct); response-length distributions; paired transitions from each model's own baseline.
3. **Uncertainty.** The 2,000 rows are repeated measures of 100 questions, so all intervals resample questions: a 95% paired bootstrap CI and an exact McNemar test for each model × perturbation effect, and a 95% bootstrap CI for the accuracy gap between every pair of models under every condition.
4. **Supervised learning.** Target: end-to-end success. Inputs known before a response: model, benchmark, condition, block, prompt length. 25% of questions are held out, so no question appears on both sides; hyper-parameters are tuned by group-aware cross-validation inside the training questions. A majority-class baseline, class-weighted logistic regression and class-weighted random forest are compared on accuracy, balanced accuracy, ROC-AUC and the share of failures caught. Permutation importance on the held-out set is reported with ±1 SD over repeats.

## Results

### Accuracy is near the ceiling

| Model | Block A | Block B | Overall |
|---|---|---|---|
| Gemini | 100.0% | 95.6% | 97.8% |
| Qwen | 99.6% | 95.2% | 97.4% |
| GPT-OSS-20B | 99.2% | 94.0% | 96.6% |
| GPT-OSS-120B | 97.2% | 94.0% | 95.6% |

![Accuracy by block](figures/Fig_Block_Comparison.png)

![Completeness: acquired, parsed and correct](figures/Fig_Completeness.png)

### Rankings move between prompt versions, but within noise

| Condition | Gemini | Qwen | GPT-OSS-20B | GPT-OSS-120B |
|---|---|---|---|---|
| baseline | 1 | 1 | 3 | 4 |
| paraphrase | 1 | 2 | 4 | 3 |
| formatting | 1 | 3 | 1 | 4 |
| instruction_position | 1 | 1 | 3 | 4 |
| irrelevant_context | 1 | 1 | 3 | 4 |

*(Rank by end-to-end accuracy; ties share a rank.)*

![Leaderboard trajectories, block A](figures/Fig_Leaderboard_Trajectories_A.png)

![Leaderboard trajectories, block B](figures/Fig_Leaderboard_Trajectories_B.png)

Each change in the table rests on one to three questions. None of the 16 condition effects excludes zero (largest change: −2 percentage points, 95% CI −5 to 0; smallest McNemar p = 0.5), and none of the 30 pairwise model gaps excludes zero (largest gap: 3 points).

![Condition effects with 95% confidence intervals](figures/Fig_Paired_Bootstrap_CI.png)

![Pairwise model gaps with 95% confidence intervals](figures/Fig_Pairwise_Model_Gaps.png)

![Paired transitions from baseline](figures/Fig_Paired_Transitions.png)

### Failure prediction: a negative result

Test set: 500 responses from 25 held-out questions, 33 failures.

| Model | Accuracy | Balanced accuracy | ROC-AUC | Failures caught |
|---|---|---|---|---|
| Always "correct" (majority baseline) | 0.934 | 0.50 | 0.50 | 0 / 33 |
| Logistic regression (class-weighted) | 0.758 | 0.42 | 0.44 | 1 / 33 |
| Random forest (class-weighted) | 0.906 | 0.49 | 0.48 | 0 / 33 |

Neither model beats the majority baseline: both are at or below chance on balanced accuracy and ROC-AUC. Permutation importance is small for every input, so pre-response metadata carries almost no information about failure here.

![Model metrics](figures/Fig_Model_Metrics.png)

![Permutation importance](figures/Fig_Feature_Importance.png)

All 20 figures, including heatmaps by block and benchmark and the response-length distributions, are in [figures/](figures/) and in the notebook.

## Findings

1. **No reliable evidence that prompt wording changes accuracy at this scale.** All 16 paired effects are compatible with zero.
2. **No reliable evidence that it changes rankings.** The observed order shifts (for example, Qwen drops from first to third under formatting), but no pairwise gap is distinguishable from zero, so neither the original nor the perturbed ranking is distinguishable from a tie.
3. **The ceiling is the limiting factor.** At 94–100% accuracy per model and block there is little room for an effect to appear; the 2,000 rows are only 100 independent questions.
4. **Failures cannot be predicted from prompt metadata here.** With 33 test failures, both supervised models perform at chance and below the majority baseline in plain accuracy.
5. **Completeness is part of performance.** Five intended responses were never returned or had no readable answer; they are counted as failures, and completion and parsing rates are reported next to accuracy.

## Recommendations

* **For model selection:** treat a single leaderboard score as a rough guide. Compare candidates on your own prompts and tasks, on matched questions, report end-to-end success with confidence intervals, and do not act on differences of one or two points.
* **For evaluation practice:** report completion and parsing failures separately and count them in end-to-end scores.

## Next steps

* Repeat the study on harder benchmarks, where these models score well below 100%, so perturbation effects have room to appear.
* Increase the number of distinct questions and sample each prompt several times to separate wording effects from run-to-run variation.
* Revisit failure prediction only with many more failures, always against the majority baseline and with balanced metrics.

## Outline of project

* [notebooks/M24_Capstone_FINAL.ipynb](notebooks/M24_Capstone_FINAL.ipynb) — the full analysis (executed)
* `data/` — the frozen 2,000-row grid
* `results/` — tables written by the notebook (effects, gaps, rankings, supervised results, feature importance, unresolved observations)
* `figures/` — 20 figures written by the notebook (PNG and SVG)
* `scripts/` — data collection, scoring and scoring check
* `docs/` — non-technical report and a PDF copy of this report
* `provenance/` — checksums of the source releases and of every file in this repository

**Run it:** open the notebook in Jupyter or Google Colab and run all cells (in Colab the first cell clones this repository; no file upload and no API key needed). Requirements: [requirements.txt](requirements.txt).

## Contact and further information

Manmohan Dash — via GitHub ([@mdashf](https://github.com/mdashf)).
