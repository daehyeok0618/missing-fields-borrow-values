"""Check the Middle donor midpoint of the W1 inputs under the Llama-3.2-1B-Instruct tokenizer.

The W1 notebook audited token counts and candidate positions (``*_token_audit.json`` in
``../hw3_runs/hw3_w1_second_model.zip``) but did not save the Middle donor midpoint that the
HW2 Revision Plan asks for. This script renders the main inputs of both tasks with the Llama chat
template exactly as the notebook did, confirms that every prompt matches the input hash saved by the
W1 run, and reports where the donor block's midpoint lies, as a fraction of the input length.

It needs ``transformers`` and a local copy of the tokenizer files of
``meta-llama/Llama-3.2-1B-Instruct`` (revision 9213176726f574b556790deb65791e0c5aa438b6; a gated
model). No model weights or GPU are needed.

    python experiments/hw3_followup_colab/llama_midpoint_check.py --tokenizer PATH/TO/SNAPSHOT
"""

import argparse
import gzip
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W1_ZIP = ROOT / "experiments/hw3_runs/hw3_w1_second_model.zip"
TASKS = {"salary": "hw2_missing_fields", "year": "hw2_year_generalization"}
LLAMA_CHAT_DATE = "01 Dec 2026"  # as in extraction.py


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tokenizer", type=Path, required=True,
                        help="local directory with the Llama-3.2-1B-Instruct tokenizer files")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    with zipfile.ZipFile(W1_ZIP) as archive:
        setup = json.loads(archive.read("setup.json"))
        saved = {}
        for name in archive.namelist():
            match = re.fullmatch(r"(salary|year)_main/batches/\d+\.json", name)
            if match:
                for record in json.loads(archive.read(name))["records"]:
                    saved[match[1], record["request_id"]] = record["input_hash"]
    if stable_hash(tokenizer.chat_template) != setup["chat_template"]:
        raise SystemExit("The chat template differs from the one used in the W1 run")

    for task, folder in TASKS.items():
        path = ROOT / "experiments" / folder / "data/main_requests.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle]
        fractions = []
        for row in rows:
            prompt = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=True,
                                                   date_string=LLAMA_CHAT_DATE)
            if saved.get((task, row["request_id"])) != stable_hash(prompt):
                raise SystemExit(f"Prompt differs from the W1 run: {row['request_id']}")
            if row["placement"] != "MIDDLE":
                continue
            encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
            offsets, count = encoded["offset_mapping"], len(encoded["input_ids"])
            user = row["messages"][-1]["content"]
            shift = prompt.rfind(user)
            donors = [(m.start() + shift, m.end() + shift)
                      for m in re.finditer(r"<document>.*?</document>", user, flags=re.S)
                      if row["donor1_name"] in m.group(0) or row["donor2_name"] in m.group(0)]
            if len(donors) != 2:
                raise SystemExit(f"Donor documents not found: {row['request_id']}")
            start, end = min(a for a, _ in donors), max(b for _, b in donors)
            tokens = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
            fractions.append((tokens[0] + tokens[-1] + 1) / (2 * count))
        print(f"{task}: {len(rows)} prompts match the W1 run; {len(fractions)} Middle inputs; "
              f"donor midpoint {min(fractions):.2%} to {max(fractions):.2%} of the input")


if __name__ == "__main__":
    main()
