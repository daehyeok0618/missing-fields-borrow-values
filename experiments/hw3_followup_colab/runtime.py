"""Shared execution and paired statistics for the HW3 follow-up notebooks."""

import csv
import json
from pathlib import Path

import numpy as np

from hw2_missing_fields.scripts.common import classify, parse, sha, stable_hash
from position_control import BATCH_SIZE, GENERATION, generate_batch, load_model, read_json, write_json


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def freeze(path, value):
    if path.exists():
        if read_json(path) != value:
            raise RuntimeError(f"Existing run does not match {path.name}. Use a separate output folder.")
    else:
        write_json(path, value)


def rendering(rows, tokenizer, **template_options):
    results = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=True, **template_options
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        results.append({**row, "prompt": prompt, "input_hash": stable_hash(prompt),
                        "input_token_count": len(ids)})
    return results


class Batches:
    def __init__(self, root, model_id, snapshot, tokenizer, source_sha, batch_size=BATCH_SIZE):
        import torch
        from importlib import metadata

        if type(batch_size) is not int or not 1 <= batch_size <= BATCH_SIZE:
            raise ValueError(f"batch_size must be an integer between 1 and {BATCH_SIZE}")
        if not torch.cuda.is_available():
            raise RuntimeError("Select a Colab GPU runtime before running inference")
        self.root, self.snapshot, self.tokenizer = root, snapshot, tokenizer
        self.batch_size = batch_size
        self.model = None
        freeze(root / "setup.json", {
            "model": model_id, "revision": Path(snapshot).name, "source_sha256": source_sha,
            "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "transformers": metadata.version("transformers"), "tokenizers": metadata.version("tokenizers"),
            "dtype": "float16", "attention": "sdpa", "generation": GENERATION, "batch_size": self.batch_size,
            "chat_template": stable_hash(tokenizer.chat_template),
        })

    def run(self, name, prompts):
        stage = self.root / name
        ordered = sorted(prompts, key=lambda r: (r["input_token_count"], r["request_id"]))
        if len({r["request_id"] for r in ordered}) != len(ordered):
            raise ValueError(f"Duplicate request ID in {name}")
        identities = [(r["request_id"], r["input_hash"], r["input_token_count"]) for r in ordered]
        freeze(stage / "inputs.json", {"n": len(ordered), "request_order_sha256": stable_hash(identities)})
        completed = {}
        for i, start in enumerate(range(0, len(ordered), self.batch_size)):
            batch = ordered[start:start + self.batch_size]
            path = stage / "batches" / f"{i:04d}.json"
            if path.exists():
                saved = read_json(path)
                records = saved["records"]
                if saved["sha256"] != stable_hash(records):
                    raise ValueError(f"Checkpoint checksum mismatch: {path}")
            else:
                if self.model is None:
                    self.model = load_model(self.snapshot)
                records = generate_batch(self.model, self.tokenizer, batch)
                write_json(path, {"records": records, "sha256": stable_hash(records)})
            if [(r["request_id"], r["input_hash"]) for r in records] != [
                (r["request_id"], r["input_hash"]) for r in batch
            ]:
                raise ValueError(f"Checkpoint inputs changed: {path}")
            completed.update((r["request_id"], r) for r in records)
            if i % 20 == 0 or len(completed) == len(ordered):
                print(f"{name}: {len(completed)}/{len(ordered)}", flush=True)
        return completed


def stats(values, indices):
    values = np.asarray(values, dtype=float)
    lo, hi = np.percentile(values[indices].mean(axis=1), [2.5, 97.5])
    return {"estimate": float(values.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "n_base": len(values)}


def score(rows, outputs):
    scored = []
    for row in rows:
        output = outputs[row["request_id"]]
        if output["input_hash"] != row["input_hash"]:
            raise ValueError("Output does not match the rendered input")
        parsed = parse(output["raw_output"])
        category = classify(row, parsed)
        queried = str(row["v1"] if row["assignment"] == "S1" else row["v2"])
        preference = (1 if parsed["normalized_value"] == queried else -1) if category == "DONOR_MATCH" else 0
        scored.append({**row, "category": category, "valid": parsed["valid"],
                       "correct": parsed["valid"] and parsed["normalized_value"] == row["gold_value"],
                       "output_value": parsed["normalized_value"], "preference": preference,
                       "truncated": output["truncated"]})
    return scored


def report(rows, base_ids, indices, placement=True):
    per_base = {base: [] for base in base_ids}
    for row in rows:
        per_base[row["base_id"]].append(row)
    vectors = {}
    for base, items in per_base.items():
        primary = [row for row in items if row["family"] == "MISSING"]
        if not primary:
            raise ValueError(f"No primary inputs for {base}")
        values = {"delta_attr": np.mean([row["preference"] for row in primary])}
        if placement:
            rates = {}
            for p in ("MIDDLE", "ADJACENT"):
                subset = [row for row in primary if row["placement"] == p]
                if not subset:
                    raise ValueError(f"Missing placement {p} for {base}")
                rates[p] = [np.mean([row["category"] == outcome for row in subset])
                            for outcome in ("DONOR_MATCH", "CONTEXT_ABSENT")]
            diff = np.subtract(rates["ADJACENT"], rates["MIDDLE"])
            values.update(delta_C=diff[0], delta_U=diff[1], delta_type=diff[0] - diff[1])
        vectors[base] = values
    results = [{"metric": key, **stats([vectors[b][key] for b in base_ids], indices)}
               for key in vectors[base_ids[0]]]
    controls = []
    for family in ("T0", "T1", "PRESENT", "N0", "MISSING"):
        subset = [row for row in rows if row["family"] == family]
        if subset:
            controls.append({"family": family, "n": len(subset), "correct": sum(r["correct"] for r in subset),
                             "valid": sum(r["valid"] for r in subset),
                             "donor_matches": sum(r["category"] == "DONOR_MATCH" for r in subset),
                             "truncated": sum(r["truncated"] for r in subset)})
    status = {"h1": "supported" if results[0]["ci95_low"] > 0 else "not_supported"}
    if placement:
        needed = [r for r in results if r["metric"] in ("delta_C", "delta_type")]
        status["h2"] = ("supported" if all(r["ci95_low"] > 0 for r in needed) else
                        "reversed" if all(r["ci95_high"] < 0 for r in needed) else "not_supported")
    return results, controls, status


def save_report(root, scored, base_ids, indices, placement=True):
    effects, controls, decisions = report(scored, base_ids, indices, placement)
    write_table(root / "contrasts.csv", effects)
    write_table(root / "controls.csv", controls)
    columns = ("request_id", "base_id", "family", "placement", "template", "assignment", "order",
               "category", "output_value", "correct", "valid", "truncated")
    write_table(root / "request_level.csv", [{key: r.get(key) for key in columns} for r in scored])
    summary = {"contrasts": effects, "controls": controls, "decisions": decisions}
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return summary
