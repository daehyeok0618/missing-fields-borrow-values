# HW3 CPU analysis

Regenerate and verify the tables from the project root with a Python environment that has NumPy installed.

```bash
python paper/analysis/hw3_analysis.py
python paper/analysis/paper_tables.py hw3
```

The verifier rebuilds the tables in memory, checks the main contrasts against the archived run summaries, and compares the saved CSVs. The HW3 check uses the saved result tables as its reference until the manuscript tables are updated.

| File | Contents |
| --- | --- |
| `table2_results.csv` | Qwen and Llama synthetic results, Annual Budget, Wikipedia, and the Wikipedia closed-book subgroup. The conditional share divides queried-label donor matches by all donor matches on primary inputs. |
| `placement_log_odds.csv` | Donor-match counts, differences in rates, and differences in pooled log odds. The sign convention is left condition minus right condition. |
| `entity_confusability.csv` | Exploratory donor-match rates for the 96 main Qwen bases per original task, by placement and across both placements. |
| `figure2_counts.csv` | Exact counts for each outcome, including string `"null"` and JSON `null` abstentions. `MISSING` rows correspond to the primary inputs and `N0` rows to the non-queried-label control. |
| `table3_by_task.csv` | W4 routing and extraction results and paired intervals for each task under semantic scoring. |

Rates and their differences in the CSVs are proportions. Multiply by 100 to report percentages and percentage points. Log-odds changes are in natural log units. The log-odds calculation uses the original paired base bootstrap and the W3 half-event adjustment at boundary rates. W3 Short Adjacent is compared to both existing placements. The W3 raw batch outputs supply the Short Adjacent string-null counts.

Descriptor overlap is the maximum number of exact activity and region matches with either donor. Name similarity is the maximum Jaccard similarity of the generated syllable sets with either donor. The shared `Institute` suffix is excluded. Name bins are zero, greater than zero through one-third, and greater than one-third. Within each stratum, 2,000 bootstrap draws resample bases with all their renderings intact. Each task has seven bases with zero name overlap, so that stratum is descriptive. Differences across strata can also reflect other differences between bases.

The Llama Founding Year development T1 result was 20/36, below the HW2 90% criterion. The W2 Wikipedia rows are descriptive because the T0 control failed both for the full sample and for the post-hoc closed-book subgroup. The CSV interpretation column flags these cases.

The analysis reads `experiments/hw2_missing_fields` and `experiments/hw2_year_generalization` for the original inputs, scored outputs, and bootstrap indices. The six run archives (W1, W2, W2 closed-book, W3, W4, W5) are in `experiments/hw3_runs/`, and `wiki_articles_draft.json` is in `experiments/hw3_followup_colab/`.
