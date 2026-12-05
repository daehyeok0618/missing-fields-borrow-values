# HW3 follow-up experiments (W1, W2, W4, W5)

Colab notebooks and source for the experiments added in the final version of the paper.
Each notebook ran on a Google Colab Tesla T4. Its raw outputs are in `../hw3_runs/`.

| Plan item | Notebook | Model | Output archive (`../hw3_runs/`) |
|---|---|---|---|
| W1 second model | `hw3_w1_second_model_colab.ipynb` | Llama-3.2-1B-Instruct | `hw3_w1_second_model.zip` |
| W2 Wikipedia set | `hw3_w2_wikipedia_year_ai_audited_colab.ipynb` | Qwen2.5-1.5B-Instruct | `hw3_w2_wikipedia_year_ai_audited.zip` |
| W2 closed-book check (post hoc) | `hw3_w2_closed_book_colab.ipynb` | Qwen2.5-1.5B-Instruct | `hw3_w2_closed_book.zip` |
| W4 probe with name routing | `hw3_w4_name_routing_colab.ipynb` | Qwen2.5-1.5B-Instruct | `hw3_w4_name_routing.zip` |
| W5 Annual Budget variant | `hw3_w5_budget_variant_colab.ipynb` | Qwen2.5-1.5B-Instruct | `hw3_w5_budget_variant.zip` |

The W3 position control is in `../hw3_position_control_colab/`.

## Running a notebook

Open the notebook in Google Colab, select a T4 GPU, and choose Run all. The notebook instructions are
in Korean.

- Each notebook carries its code and inputs as an embedded archive and checks its SHA-256 before
  running, so it does not need this repository.
- **W1:** Llama-3.2-1B-Instruct is a gated model. Request access on Hugging Face, then enter a read
  token in the hidden prompt, or set `HF_AUTH_MODE = "colab_secret"` and store it as the Colab secret
  `HF_TOKEN`. The token is not stored in the notebook or its outputs.
- **W2 closed-book:** upload `hw3_w2_wikipedia_year_ai_audited.zip` (from `../hw3_runs/`) and
  `wiki_articles_draft.json` to `/content` first.
- Each run produces a ZIP with the raw model outputs and the scored results. Except for the
  closed-book check, the ZIP also has a `setup.json` that records the GPU, library versions, and
  model revision.

The saved notebooks have their outputs cleared. Every number in the paper is computed from the
archives in `../hw3_runs/` (see the top-level README).

## Source files

| File | Purpose |
|---|---|
| `build_notebooks.py` | Builds the W1, W2, W4, and W5 notebooks. It was run in the project workspace (it reads the HW2 release one level up and a local model snapshot), so it does not run from this repository as is. |
| `runtime.py`, `extraction.py`, `budget.py`, `routing.py` | Inference, scoring, and statistics code that the notebooks embed |
| `prepare_wiki_articles.py` | Fetches the candidate Wikipedia revisions and drafts the W2 article triples |
| `wiki_articles_draft.json` | The 32 W2 article triples used in the run (despite the file name, this is the final version; its SHA-256 is checked by the notebook and by `paper/analysis/hw3_analysis.py`) |
| `wiki_articles_source_audit.json` | Record of the AI-assisted source audit (96 pinned revisions, 32 target excerpts) |
| `wiki_articles_review.csv` | The same 96 documents as a table, one row per document |
| `llama_midpoint_check.py` | Run after the W1 notebook (not embedded in it): renders the W1 main inputs with the Llama chat template, checks every prompt against the input hash saved by the W1 run, and reports the Middle donor midpoint (50.42–50.87% for Salary, 50.47–50.86% for Founding Year). Needs `transformers` and the Llama tokenizer files, but no model weights or GPU. |

The `.py` files here are the latest versions, which the W2 and W5 notebooks embed. The W1 and W4
notebooks embed earlier versions of `runtime.py` (W1, W4) and `extraction.py` (W1). The code that
produced each result is the code inside its notebook.

## Wikipedia data

Each W2 document is an edited excerpt of an English Wikipedia article. `wiki_articles_draft.json`
gives, for every excerpt, the article title and a permanent link to the revision it was taken from
(`revision_url`). The excerpts are licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), like the Wikipedia text they adapt.
Before the run, the excerpts and founding years were verified by an AI-assisted audit
(`wiki_articles_source_audit.json`). After the run, every edit was also checked by hand against the
pinned revisions. The audit file records `"human_review_completed": false` because it describes the
state at the time of the run; the W2 notebook checks this value, so it is left unchanged.
