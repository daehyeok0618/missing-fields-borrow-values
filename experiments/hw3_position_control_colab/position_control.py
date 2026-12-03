"""Run and analyze the HW3 short-adjacent position control."""

import copy
import csv
import json
import os
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

from hw2_missing_fields.scripts.common import classify, parse, sha, stable_hash


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
BATCH_SIZE = 16
GENERATION = {
    "do_sample": False,
    "num_beams": 1,
    "num_return_sequences": 1,
    "repetition_penalty": 1.1,
    "max_new_tokens": 96,
    "use_cache": True,
}
TASKS = ("salary", "year")
PLACEMENTS = ("MIDDLE", "ADJACENT", "SHORT_ADJACENT")
CONTRASTS = (
    ("SHORT_ADJACENT", "MIDDLE"),
    ("ADJACENT", "MIDDLE"),
    ("ADJACENT", "SHORT_ADJACENT"),
)
OUTCOMES = ("ABSTAIN", "DONOR_MATCH", "OTHER_IN_CONTEXT", "CONTEXT_ABSENT", "INVALID")
DONOR_LABEL_OUTCOMES = ("DONOR_MATCH_QUERIED", "DONOR_MATCH_COMPETING")
BACKGROUND = re.compile(r"\n\n<background>\n.*?\n</background>", re.S)
DOCUMENT = re.compile(r"(?ms)^<document>\n.*?\n</document>")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def dataset(root, task):
    with (root / task / "pairs.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def donor_tokens(prompt, encoded):
    _, first_donor, last_donor = DOCUMENT.finditer(prompt)
    question_start = prompt.rindex("Question:")
    start, end = first_donor.start(), last_donor.end()
    donor_positions = [
        i for i, (a, b) in enumerate(encoded.offset_mapping) if a < end and b > start
    ]
    question = next(i for i, (_, b) in enumerate(encoded.offset_mapping) if b > question_start)
    return donor_positions[0], question - donor_positions[-1] - 1, [
        encoded.input_ids[i] for i in donor_positions
    ]


def prepare(rows, tokenizer):
    """Remove the trailing background and audit the rendered short prompts."""
    prepared = []
    for row in rows:
        middle = row["messages"]
        three_documents = list(DOCUMENT.finditer(middle[1]["content"]))
        backgrounds = list(BACKGROUND.finditer(middle[1]["content"]))
        if len(three_documents) != 3 or len(backgrounds) != 2:
            raise ValueError(f"Unexpected block structure in {row['request_id']}")
        prefix, suffix = backgrounds
        if not prefix.end() < three_documents[1].start() < three_documents[-1].end() == suffix.start():
            raise ValueError(f"Unexpected Middle layout in {row['request_id']}")
        left, right = middle[1]["content"][:suffix.start()], middle[1]["content"][suffix.end():]
        if not right.startswith("\n\nQuestion:"):
            raise ValueError(f"Unexpected question boundary in {row['request_id']}")
        short = [middle[0], {**middle[1], "content": left + right}]
        original_prompt, short_prompt = [
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            for messages in (middle, short)
        ]
        original, shortened = [
            tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
            for prompt in (original_prompt, short_prompt)
        ]
        start, gap, tokens = donor_tokens(original_prompt, original)
        short_start, short_gap, short_tokens = donor_tokens(short_prompt, shortened)
        if (
            len(original.input_ids) != row["input_token_count"]
            or start != row["middle_donor_start"]
            or gap != row["middle_query_distance"]
            or short_start != start
            or short_gap != 0
            or tokens != short_tokens
            or len(shortened.input_ids) >= len(original.input_ids)
        ):
            raise ValueError(f"Position control audit failed for {row['request_id']}")
        prepared.append({
            **row,
            "request_id": row["request_id"].removesuffix("_MIDDLE") + "_SHORT_ADJACENT",
            "messages": short,
            "input_hash": stable_hash(short),
            "input_token_count": len(shortened.input_ids),
            "donor_start": short_start,
            "donor_query_distance": short_gap,
            "prompt": short_prompt,
        })
    return prepared


def load_tokenizer(model_path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    return tokenizer


def load_model(model_path, device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM

    torch.backends.cuda.matmul.allow_tf32 = False
    dtype = torch.float16 if device == "cuda" else torch.float32
    return AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=dtype, attn_implementation="sdpa"
    ).eval().to(device)


def generate_batch(model, tokenizer, rows, device="cuda"):
    import torch

    enc = tokenizer(
        [row["prompt"] for row in rows], add_special_tokens=False, padding=True, return_tensors="pt"
    ).to(device)
    if enc.attention_mask.sum(1).tolist() != [row["input_token_count"] for row in rows]:
        raise ValueError("Batched input lengths differ from the audited lengths")
    config = copy.deepcopy(model.generation_config)
    for key, value in GENERATION.items():
        setattr(config, key, value)
    config.temperature = config.top_p = config.top_k = None
    config.pad_token_id = tokenizer.pad_token_id
    eos = config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    with torch.inference_mode():
        generated = model.generate(**enc, generation_config=config)
    records = []
    for row, ids in zip(rows, generated[:, enc.input_ids.shape[1]:].tolist(), strict=True):
        end = next((i + 1 for i, token in enumerate(ids) if token in eos_ids), None)
        ids = ids[:end]
        text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        records.append({
            "request_id": row["request_id"],
            "input_hash": row["input_hash"],
            "generated_token_ids": ids,
            "raw_output": text,
            "truncated": end is None and len(ids) >= GENERATION["max_new_tokens"],
        })
    return records


def run(root, output, model_path, tokenizer, prepared):
    import time

    import torch
    import transformers
    import tokenizers

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for the W3 run")
    output.mkdir(parents=True, exist_ok=True)
    setup = {
        "protocol": sha(root / "manifest.json"),
        "model": MODEL,
        "revision": REVISION,
        "generation": GENERATION,
        "dtype": "float16",
        "attention": "sdpa",
        "batch_size": BATCH_SIZE,
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "chat_template": stable_hash(tokenizer.chat_template),
    }
    setup_path = output / "setup.json"
    if setup_path.exists() and read_json(setup_path) != setup:
        raise RuntimeError("Existing checkpoints use a different setup")
    write_json(setup_path, setup)
    model = None
    for task, rows in prepared.items():
        started = time.monotonic()
        ordered = sorted(rows, key=lambda row: (row["input_token_count"], row["request_id"]))
        batches = [ordered[i:i + BATCH_SIZE] for i in range(0, len(ordered), BATCH_SIZE)]
        records = []
        newly_generated = 0
        for i, batch in enumerate(batches):
            path = output / task / "batches" / f"{i:04d}.json"
            if path.exists():
                result = read_json(path)
                if [(r["request_id"], r["input_hash"]) for r in result] != [
                    (r["request_id"], r["input_hash"]) for r in batch
                ]:
                    raise RuntimeError(f"Batch checkpoint mismatches input: {path}")
            else:
                if model is None:
                    model = load_model(model_path)
                result = generate_batch(model, tokenizer, batch)
                write_json(path, result)
                newly_generated += len(result)
            records.extend(result)
            if (i + 1) % 10 == 0 or i + 1 == len(batches):
                print(f"{task}: {len(records)}/{len(rows)} complete", flush=True)
        report = analyze(root, output, task, rows, records)
        write_json(output / task / "session.json", {
            "completed": len(records),
            "newly_generated": newly_generated,
            "wall_seconds_this_session": time.monotonic() - started,
            "truncated": sum(record["truncated"] for record in records),
        })
        print(json.dumps(report, indent=2), flush=True)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, output, task, rows, records):
    predictions = {record["request_id"]: record for record in records}
    if len(predictions) != len(records) or set(predictions) != {row["request_id"] for row in rows}:
        raise ValueError("Short Adjacent predictions are incomplete or duplicated")
    task_output = output / task
    task_output.mkdir(parents=True, exist_ok=True)
    bootstrap = read_json(root / task / "bootstrap_manifest.json")
    base_ids = bootstrap["base_ids"]
    indices = np.load(root / task / "bootstrap_indices.npy", allow_pickle=False)
    if indices.shape != (bootstrap["repetitions"], len(base_ids)):
        raise ValueError("Unexpected bootstrap shape")
    counts = Counter()
    classified = []
    for row in rows:
        prediction = predictions[row["request_id"]]
        if prediction["input_hash"] != row["input_hash"]:
            raise ValueError("Prediction input hash mismatch")
        parsed = parse(prediction["raw_output"])
        short_category = classify(row, parsed)
        categories = {p: row["hw2"][p]["category"] for p in PLACEMENTS[:2]}
        categories["SHORT_ADJACENT"] = short_category
        classified.append({
            "request_id": row["request_id"],
            "base_id": row["base_id"],
            "family": row["family"],
            "template": row["template"],
            "assignment": row["assignment"],
            "order": row["order"],
            **{placement.lower(): category for placement, category in categories.items()},
        })
        for placement, category in categories.items():
            counts[row["family"], placement, row["base_id"], category] += 1
            if row["family"] == "MISSING" and category == "DONOR_MATCH":
                value = parsed if placement == "SHORT_ADJACENT" else parse(row["hw2"][placement]["raw_output"])
                queried = str(row["v1"] if row["assignment"] == "S1" else row["v2"])
                label = "DONOR_MATCH_QUERIED" if value["normalized_value"] == queried else "DONOR_MATCH_COMPETING"
                counts[row["family"], placement, row["base_id"], label] += 1

    rates, contrasts = [], []
    for family, per_base in (("MISSING", 12), ("N0", 6)):
        vectors = {}
        n = per_base * len(base_ids)
        categories = OUTCOMES + DONOR_LABEL_OUTCOMES if family == "MISSING" else OUTCOMES
        for placement in PLACEMENTS:
            for base_id in base_ids:
                total = sum(counts[family, placement, base_id, category] for category in OUTCOMES)
                if total != per_base:
                    raise ValueError(f"Unbalanced outcome counts: {family}, {placement}, {base_id}")
            for category in categories:
                values = np.array([counts[family, placement, bid, category] for bid in base_ids])
                vectors[placement, category] = values / per_base
                rates.append({
                    "family": family, "placement": placement, "outcome": category,
                    "count": int(values.sum()), "n": n, "rate": float(values.sum() / n),
                })
        pooled = {key: vector.mean() for key, vector in vectors.items()}
        draws = {key: vector[indices].mean(axis=1) for key, vector in vectors.items()}

        def metrics(data, left, right):
            c_left, c_right = [data[p, "DONOR_MATCH"] for p in (left, right)]
            delta_c = c_left - c_right
            delta_u = data[left, "CONTEXT_ABSENT"] - data[right, "CONTEXT_ABSENT"]
            results = {"delta_C": delta_c, "delta_U": delta_u, "delta_type": delta_c - delta_u}
            if family == "MISSING":
                results["delta_C_queried_label"] = data[left, "DONOR_MATCH_QUERIED"] - data[right, "DONOR_MATCH_QUERIED"]
                results["delta_C_competing_label"] = data[left, "DONOR_MATCH_COMPETING"] - data[right, "DONOR_MATCH_COMPETING"]
                # Replace boundary rates with a half event or half non-event for finite logits.
                p = np.clip([c_left, c_right], 0.5 / n, 1 - 0.5 / n)
                logits = np.log(p) - np.log1p(-p)
                results["delta_C_log_odds"] = logits[0] - logits[1]
            return results

        for left, right in CONTRASTS:
            effects = metrics(pooled, left, right)
            replicate_effects = metrics(draws, left, right)
            for metric, estimate in effects.items():
                low, high = np.percentile(replicate_effects[metric], [2.5, 97.5])
                contrasts.append({
                    "family": family, "contrast": f"{left} - {right}", "metric": metric,
                    "estimate": float(estimate), "ci95_low": float(low), "ci95_high": float(high),
                    "n_base": len(base_ids),
                })
    write_csv(task_output / "outcomes.csv", rates)
    write_csv(task_output / "request_level.csv", classified)
    write_csv(task_output / "contrasts.csv", contrasts)
    summary = {
        "task": task, "n_short_requests": len(rows), "n_base": len(base_ids),
        "primary": next(r for r in contrasts if r["family"] == "MISSING"
                        and r["contrast"] == "SHORT_ADJACENT - MIDDLE" and r["metric"] == "delta_C"),
        "n0": next(r for r in contrasts if r["family"] == "N0"
                   and r["contrast"] == "SHORT_ADJACENT - MIDDLE" and r["metric"] == "delta_C"),
    }
    write_json(task_output / "summary.json", summary)
    return summary
