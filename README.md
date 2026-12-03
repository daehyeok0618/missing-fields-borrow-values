# When Missing Fields Borrow Values

Code, data, raw model outputs, and analysis scripts for the paper
*When Missing Fields Borrow Values: Diagnosing Cross-Document Contamination in Information Extraction*
(CSE4057 term paper; final version, HW3).

All model outputs were generated on a Google Colab Tesla T4 with `Qwen/Qwen2.5-1.5B-Instruct` and,
for the second-model experiment, `meta-llama/Llama-3.2-1B-Instruct`. Every number in the paper can be
recomputed on a CPU from the released raw outputs, and the model runs can be repeated on a Colab T4
with the included notebooks. The files of the HW2 version are kept unchanged.

## Contents

| Path | Contents |
|---|---|
| `experiments/hw2_missing_fields/` | Salary task: protocol-locked code, configuration, and data; raw outputs (`runs/`); results |
| `experiments/hw2_year_generalization/` | Founding Year task, same structure |
| `experiments/hw2_holdout_colab/` | HW2 version of the Route–Propose–Verify probe: code, Colab notebook, holdout outputs |
| `experiments/hw2_t4_rerun_colab/` | Colab notebook that runs both main experiments on a T4 |
| `experiments/hw3_followup_colab/` | HW3 experiments: second model (W1), Wikipedia set (W2), probe with name routing (W4), Annual Budget variant (W5) |
| `experiments/hw3_position_control_colab/` | HW3 position control (W3, Short Adjacent) |
| `experiments/hw3_runs/` | Raw outputs and results of the six HW3 Colab runs (ZIP archives) |
| `paper/` | Scripts that draw the figures and rebuild and check every table and number of the paper |
| `restore_data.py` | Restores the compressed request files and checks all protocol-locked files |

## Environment

- **Model runs:** Google Colab, Tesla T4 (16 GB); Python 3.13.16, PyTorch 2.14.1 (CUDA 13.0),
  Transformers 4.57.6, tokenizers 0.22.2. FP16, greedy decoding, no training.
  `Qwen/Qwen2.5-1.5B-Instruct` at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`;
  `meta-llama/Llama-3.2-1B-Instruct` at revision `9213176726f574b556790deb65791e0c5aa438b6`
  (a gated model; see `experiments/hw3_followup_colab/README.md`).
  The notebooks install the pinned libraries.
- **Reanalysis (CPU only, no model or GPU):** Python 3.10 or later (checked with 3.10 and 3.13) with
  `requirements-cpu.txt` (NumPy 2.2.6, Matplotlib 3.10.9).

## Reproduce the tables and figures (CPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-cpu.txt
python restore_data.py
```

Then, from the repository root:

| Paper item (final version) | Command |
|---|---|
| Main results, outcome counts, controls, position control, entity confusability, and probe tables | `python paper/analysis/hw3_analysis.py`<br>`python paper/analysis/paper_tables.py hw3`<br>`python paper/analysis/hw3_tables.py --out paper/tables` |
| Figure 2 (outcomes by placement) | `python paper/figures/make_fig2_hw3.py` |
| Figure 3 (subsets) | `python paper/figures/make_fig3.py` |
| Figure 1 | `pip install python-pptx` then `python paper/figures/make_fig1.py fig1.pptx fig1.png` |
| Sampled outputs (Appendix) | `python paper/analysis/sample_examples.py` |

`hw3_analysis.py` reads the original HW2 outputs and the archives in `experiments/hw3_runs/` and
writes the result tables to `paper/analysis/hw3_results/` (its `README.md` defines every column).
`paper_tables.py hw3` rebuilds these tables in memory, checks the main contrasts against the summaries
saved by the Colab runs, and compares every value with the saved CSV files. `hw3_tables.py` writes the
LaTeX bodies of the tables from the saved results; if the URW Times font metrics
(`fonts-urw-base35`) are installed, it also checks that each table fits its column.

### HW2 version

The tables of the HW2 version are rebuilt and checked against the numbers printed in that version:

| HW2 paper item | Command |
|---|---|
| Table 2 (main results) | `python -m experiments.hw2_missing_fields.scripts.analyze`<br>`python -m experiments.hw2_year_generalization.scripts.analyze`<br>`python paper/analysis/paper_tables.py main` |
| Table 3 (probe) | `python -c "from experiments.hw2_holdout_colab.analysis import analyze; analyze('experiments/hw2_holdout_colab/imported_runs/holdout_v1_828a82fc0e26/results')"`<br>`python paper/analysis/paper_tables.py probe` |
| Table 5 (Appendix B, outcomes) | `python paper/analysis/paper_tables.py outcomes` |
| Numbers in Section 6 | `python -m experiments.hw2_missing_fields.posthoc_null_diagnostic`<br>`python paper/analysis/paper_tables.py analysis` |
| Figure 2 | `python paper/figures/make_fig2.py` |

The two `analyze` commands verify every protocol-locked file, re-parse every raw output, and rewrite
`results/` with the same bootstrap draws. In these modes `paper_tables.py` prints each table and
checks every value against the number printed in the HW2 version; it stops with an error if any value
differs. For the HW2 version we ran all of these steps in a fresh clone with a new virtual environment
(Python 3.13 and the pinned packages). Each step took under five seconds. All regenerated result files
(CSV, JSON, JSONL) were byte-identical to the released ones, and `paper_tables.py` confirmed all 52
values. Figure files are redrawn with the same content, but their bytes can differ (embedded metadata
and font subsets).

## Re-run the models (Colab T4)

- **Main experiments:** open `experiments/hw2_t4_rerun_colab/hw2_t4_rerun_colab.ipynb` in Google
  Colab, select a T4 GPU, and choose Run all. It restores the locked files, runs `infer` (development
  and main splits) and `analyze` for each task without modification, and downloads a ZIP of the
  outputs. The main split took about 45 minutes per task. Outside the notebook, pass
  `--device cuda:0` to `infer` (see `experiments/*/reproduce.md`).
- **HW3 experiments (W1–W5):** one notebook per experiment in `experiments/hw3_followup_colab/` and
  `experiments/hw3_position_control_colab/` (see the README in each folder). Each notebook embeds its
  code and inputs and checks them by SHA-256.
- **HW2 probe:** run `experiments/hw2_holdout_colab/hw2_holdout_colab.ipynb` on a Colab T4
  (see `experiments/hw2_holdout_colab/README.md`).

## Seeds

Decoding is greedy, so generation uses no sampling seed. Every bootstrap uses 2,000 resamples of base
examples.

| Purpose | Seed |
|---|---|
| Salary data (development, main) | 2026103101, 2026103102 |
| Founding Year data (development, main) | 2026110201, 2026110202 |
| HW2 probe holdout data | 2026111011 |
| HW3 probe holdout data (W4) | 2026120103 |
| Bootstrap: Salary, Founding Year | 2026103103, 2026110203 |
| Bootstrap: second model, position control | the draws of the original task are reused |
| Bootstrap: Annual Budget | the Salary draws are reused |
| Bootstrap: Wikipedia set, closed-book subset, entity confusability strata | 2026120102, 2026120302, 2026120303 |
| Bootstrap: probe (HW2 and HW3) | 2026111012 |
| Sampled outputs in the Appendix | 20261116 |

## Protocol locks

Before any model output, the inputs, prompts, scripts, and configuration of each HW2 experiment were
fixed by SHA-256 in `runs/<run_id>/protocol_lock.json`. The scripts check these hashes and stop if a
locked file has changed, so locked files must not be edited.

## Data and licenses

- **Code:** MIT License (see `LICENSE`).
- **Synthetic data:** CC BY 4.0. All entities and values in the synthetic tasks are generated.
- **Background text:** paragraphs from *Alice's Adventures in Wonderland* (Project Gutenberg eBook
  #11), which is in the public domain in the United States.
- **Wikipedia excerpts (W2):** CC BY-SA 4.0. They are edited excerpts of English Wikipedia articles;
  `experiments/hw3_followup_colab/wiki_articles_draft.json` lists the article title and a permanent
  link to the source revision of each excerpt. The copies of these excerpts inside
  `experiments/hw3_runs/hw3_w2_wikipedia_year_ai_audited.zip` and the W2 notebook are under the same
  license.
