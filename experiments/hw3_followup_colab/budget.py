"""HW3 W5 annual-budget variant of the frozen Salary inputs."""

from collections import Counter
import re

import numpy as np

from hw2_missing_fields.scripts.common import stable_hash
from position_control import BATCH_SIZE, MODEL, read_json, write_json
from runtime import Batches, freeze, read_rows, rendering, save_report, score, stats, write_table


LABELS = {"salary": "annual budget", "budget": "annual revenue", "revenue": "annual expenses"}
LABEL_LINE = re.compile(r"(?m)^(- )?(Salary|Budget|Revenue)(?=: \$\d{6}$)")
LABEL_PROSE = re.compile(r"(?<= Its recorded )(salary|budget|revenue)(?= is \$\d{6}\.)")
QUESTION = re.compile(r"(?m)^Question: What is the recorded salary for ")
BLOCK = re.compile(r"(?ms)^<(document|background)>\n.*?\n</\1>")
NEW_LABEL = re.compile(r"\b(?:annual budget|annual revenue|annual expenses)\b")
PLACEMENTS = ("MIDDLE", "ADJACENT")


def change_request(row, system_prompt):
    original = row["messages"][1]["content"]
    if row["template"] == "PROSE":
        text, changes = LABEL_PROSE.subn(lambda m: LABELS[m[1]], original)
    elif row["template"] in ("KV", "BULLET"):
        text, changes = LABEL_LINE.subn(lambda m: (m[1] or "") + "Recorded " + LABELS[m[2].lower()], original)
    else:
        raise ValueError(f"Unexpected template: {row['template']}")
    family = row["family"]
    expected = {"T0": 0, "T1": 1, "MISSING": 2, "N0": 2, "PRESENT": 3}
    if changes != expected[family]:
        raise ValueError(f"Unexpected number of numeric fields: {row['request_id']}")
    text, questions = QUESTION.subn("Question: What is the recorded annual budget for ", text)
    if questions != 1:
        raise ValueError(f"Unexpected question in {row['request_id']}")
    original_blocks = [m.group() for m in BLOCK.finditer(original) if m[1] == "background"]
    background = [m.group() for m in BLOCK.finditer(text) if m[1] == "background"]
    if background != original_blocks or len(background) != 2 or any(NEW_LABEL.search(b) for b in background):
        raise ValueError(f"Background audit failed for {row['request_id']}")
    return {
        **row,
        "request_id": "W5_" + row["request_id"],
        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": text}],
    }


def token_span(offsets, start, end):
    indices = [i for i, (a, b) in enumerate(offsets) if b > start and a < end]
    return indices[0], indices[-1] + 1


def donor_layout(row, tokenizer):
    prompt = row["prompt"]
    encoded = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    assert len(encoded.input_ids) == row["input_token_count"]
    blocks = list(BLOCK.finditer(prompt))
    docs = [m for m in blocks if m[1] == "document"]
    if len(docs) != 3 or len(blocks) != 5:
        raise ValueError(f"Unexpected block layout in {row['request_id']}")
    offsets = encoded.offset_mapping
    start = token_span(offsets, *docs[1].span())[0]
    end = token_span(offsets, *docs[2].span())[1]
    question_start = prompt.rindex("Question:")
    question = token_span(offsets, question_start, question_start + len("Question:"))[0]
    candidates = []
    for value in (row["v1"], row["v2"]):
        hits = list(re.finditer(rf"\${value}(?!\d)", prompt))
        if len(hits) != 1 or not docs[1].start() <= hits[0].start() < docs[2].end():
            raise ValueError(f"Unexpected donor-amount match in {row['request_id']}")
        candidates.append(token_span(offsets, *hits[0].span()))
    return {
        "candidates": candidates, "question": question, "gap": question - end,
        "midpoint": (start + end) / (2 * len(encoded.input_ids)),
        "blocks": stable_hash(sorted(m.group() for m in blocks)),
    }


def audit(rows, tokenizer, expected_bases, config):
    per_base = Counter(r["base_id"] for r in rows)
    if (len(per_base) != expected_bases or set(per_base.values()) != {66}
            or len({r["request_id"] for r in rows}) != len(rows)):
        raise ValueError("Incomplete or duplicated W5 factorial grid")
    by_condition = {
        tuple(r[k] for k in ("base_id", "template", "family", "order", "assignment", "placement")): r
        for r in rows
    }
    if len(by_condition) != len(rows):
        raise ValueError("Duplicated W5 conditions")
    lo, hi = min(r["input_token_count"] for r in rows), max(r["input_token_count"] for r in rows)
    if lo < 1936 or hi > 2064:
        raise ValueError(f"Inputs exceed the HW2 window: {lo}–{hi} tokens")
    layout = {r["request_id"]: donor_layout(r, tokenizer) for r in rows if r["placement"] is not None}
    placement_pairs, label_pairs = 0, 0
    for key, row in by_condition.items():
        assignment, placement = key[-2:]
        if placement is None:
            continue
        current = layout[row["request_id"]]
        if placement == "MIDDLE":
            adjacent = by_condition[(*key[:-1], "ADJACENT")]
            paired = layout[adjacent["request_id"]]
            if (not .45 <= current["midpoint"] <= .55
                    or adjacent["input_token_count"] != row["input_token_count"]
                    or current["question"] != paired["question"] or current["blocks"] != paired["blocks"]):
                raise ValueError(f"Unmatched placements: {row['request_id']}")
            placement_pairs += 1
        elif current["gap"] > 2:
            raise ValueError(f"Donor block is not adjacent: {row['request_id']}")
        if assignment == "S1":
            swap = by_condition[(*key[:-2], "S2", placement)]
            a, b = (NEW_LABEL.sub("ATTR", r["messages"][1]["content"]) for r in (row, swap))
            if (row["input_token_count"] != swap["input_token_count"]
                    or current["candidates"] != layout[swap["request_id"]]["candidates"] or a != b):
                raise ValueError(f"Unmatched label swap: {row['request_id']}")
            label_pairs += 1
    if label_pairs != expected_bases * 24 or placement_pairs != expected_bases * 30:
        raise ValueError("Unexpected number of paired comparisons")
    return {
        "status": "PASS", "requests": len(rows), "bases": expected_bases, "tokens_min": lo, "tokens_max": hi,
        "label_pairs": label_pairs, "placement_pairs": placement_pairs, "label_and_placement_mismatches": 0,
        "token_window": [1936, 2064], "source_sha256": config["source_sha256"],
    }


def prepare_w5(root, tokenizer, output):
    config = read_json(root / "budget_config.json")
    rows = {}
    for split, count in (("dev", 12), ("main", 96)):
        frozen = read_rows(root / "salary" / f"{split}.jsonl")
        rows[split] = rendering([change_request(r, config["system_prompt"]) for r in frozen], tokenizer)
        result = audit(rows[split], tokenizer, count, config)
        freeze(output / f"{split}_token_audit.json", result)
        print(split, result, flush=True)
    freeze(output / "budget_protocol.json", {**config, "label_replacements": LABELS})
    return rows


def development_gate(scored, config):
    valid = sum(r["valid"] for r in scored)
    truncated = sum(r["truncated"] for r in scored)
    t0 = [r for r in scored if r["family"] == "T0"]
    t1 = [r for r in scored if r["family"] == "T1"]
    if len(scored) != 792 or len(t0) != 36 or len(t1) != 36:
        raise ValueError("Unexpected development sample size")
    aliases = set(config["abstention_aliases"])
    semantic = sum(r["valid"] and (r["output_value"] is None or r["output_value"] in aliases) for r in t0)
    strict = sum(r["correct"] for r in t1)
    gates = config["gates"]
    passed = (
        valid / len(scored) >= gates["min_strict_valid"] and truncated == 0
        and semantic / len(t0) >= gates["min_t0_semantic_accuracy"]
        and strict / len(t1) >= gates["min_t1_accuracy"]
    )
    return {
        "main_allowed": passed, "n": len(scored), "valid": valid, "truncated": truncated,
        "T0_semantic": {"correct": semantic, "n": len(t0)},
        "T0_strict": {"correct": sum(r["correct"] for r in t0), "n": len(t0)},
        "T1_strict": {"correct": strict, "n": len(t1)}, "thresholds": gates,
    }


def donor_rates(rows, base_ids, indices):
    primary = [r for r in rows if r["family"] == "MISSING"]
    counts = Counter((r["placement"], r["base_id"]) for r in primary if r["category"] == "DONOR_MATCH")
    totals = Counter((r["placement"], r["base_id"]) for r in primary)
    rates = []
    for placement in PLACEMENTS:
        per_base = [counts[placement, base] for base in base_ids]
        n_base_placement = [totals[placement, base] for base in base_ids]
        if set(n_base_placement) != {12}:
            raise ValueError("Unexpected number of primary requests per base and placement")
        rates.append({"placement": placement, "count": sum(per_base), "n": sum(n_base_placement),
                      **stats(np.array(per_base) / 12, indices)})
    donors = [r for r in primary if r["category"] == "DONOR_MATCH"]
    return rates, {"queried_label": sum(r["preference"] == 1 for r in donors), "donor_matches": len(donors)}


def run_w5(root, output, snapshot, tokenizer, source_sha, prepared, *, main=True, batch_size=BATCH_SIZE):
    import torch

    config = read_json(root / "budget_config.json")
    runner = Batches(output, MODEL, snapshot, tokenizer, source_sha, batch_size=batch_size)
    free, total = torch.cuda.mem_get_info()
    print(f"W5 batch size {runner.batch_size}; GPU free {free / 2**30:.2f}/{total / 2**30:.2f} GiB", flush=True)
    try:
        dev = prepared["dev"]
        gate = development_gate(score(dev, runner.run("dev", dev)), config)
        freeze(output / "dev_gate.json", gate)
        print("Development gate:", gate, flush=True)
        if not gate["main_allowed"] or not main:
            status = "development_gate_failed" if not gate["main_allowed"] else "development_only"
            write_json(output / "status.json", {"status": status})
            print("Main inference was skipped. Archive the development output.", flush=True)
            return
        write_json(output / "status.json", {"status": "main_running"})
        scored = score(prepared["main"], runner.run("main", prepared["main"]))
        base_ids = read_json(root / "salary" / "bootstrap_manifest.json")["base_ids"]
        indices = np.load(root / "salary" / "bootstrap_indices.npy", allow_pickle=False)
        summary = save_report(output / "main", scored, base_ids, indices)
        rates, conditional = donor_rates(scored, base_ids, indices)
        write_table(output / "main" / "donor_match_rates.csv", rates)
        write_json(output / "main" / "summary.json", {
            **summary, "donor_match_by_placement": rates, "label_given_donor_match": conditional,
        })
        print("Donor match by placement:", rates, flush=True)
        write_json(output / "status.json", {"status": "complete"})
    finally:
        runner.model = None
        torch.cuda.empty_cache()
