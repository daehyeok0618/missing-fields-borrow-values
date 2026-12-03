"""Evaluate exact body-name routing and the existing relation verifier on a fresh holdout."""

import json
import re
import unicodedata
from types import SimpleNamespace

import numpy as np

from hw2_holdout_colab import core
from hw2_holdout_colab.engine import Generator, preflight
from hw2_holdout_colab.protocol import PROTOCOL
from hw2_holdout_colab.statistics import correct
from position_control import load_model, read_json, write_json
from runtime import freeze, read_rows, stats, write_table


HEADER = re.compile(r"^(?:Organization(?: memo)?:\s*(?P<header>[^\n]+)|(?P<prose>[^\n]+?) specializes in )")
TAG = re.compile(r'(?m)^<document id="[^"\n]+">$')
METHODS = ("standard", "name_route_propose", "name_route_propose_verify",
           "gold_route_propose_verify", "name_route_schema_parser")


def normalize(name):
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


def route(question, bodies):
    query = normalize(question)
    matches = []
    for index, body in enumerate(bodies):
        match = HEADER.match(body)
        if match:
            name = match["header"] or match["prose"]
            if re.search(r"(?<!\w)" + re.escape(normalize(name)) + r"(?!\w)", query):
                matches.append((index, name))
    return matches[0] if len(matches) == 1 else None


def no_tags(messages):
    return [{**item, "content": TAG.sub("<document>", item["content"])} for item in messages]


def cases(root, tokenizer):
    samples = read_rows(root / "probe_inputs.jsonl")
    labels = read_json(root / "probe_gold.json")
    if len(samples) != 2304 or set(labels) != {sample["id"] for sample in samples}:
        raise ValueError("W4 input identity mismatch")
    results = []
    for sample in samples:
        docs = sample["docs"]
        question = sample["question"]
        named = route(question, [doc["text"] for doc in docs])
        gold = next(i for i, doc in enumerate(docs) if doc["id"] == sample["target_id"])
        standard = no_tags(core.old.make_messages(core.old.public_view(sample)))
        length = len(tokenizer.apply_chat_template(standard, add_generation_prompt=True, tokenize=True))
        if length > PROTOCOL["max_prompt_tokens"]:
            raise ValueError(f"Overlong probe prompt: {sample['id']}")
        if any(item["content"].count('<document id="') for item in standard):
            raise ValueError("Document identity tag in the model input")
        results.append({"sample": sample, "standard": standard, "route": named, "gold": gold, "length": length})
    return results, labels


def view_for(sample, index, name):
    return {"docs": [{"id": name, "text": sample["docs"][index]["text"]}],
            "target_id": name, "question": sample["question"], "task": sample["task"]}


def propose_and_verify(view, generator):
    proposal = core.old.parse(generator.generate(no_tags(core.old.target_messages(view)), "propose")["raw_output"])
    candidate = core.canonical_candidate(proposal)
    if candidate is None:
        return proposal, proposal
    response = generator.generate(core.old.relation_messages(view, candidate), "verify",
                                  PROTOCOL["relation_max_new_tokens"], mode="constrained")
    verdict, _ = core.old.relation_decision(proposal, response["raw_output"], response["truncated"])
    return proposal, verdict


def decide(item, generator):
    sample, found, gold_index = (item[k] for k in ("sample", "route", "gold"))
    standard = core.old.parse(generator.generate(item["standard"], "standard")["raw_output"])
    gold_view = view_for(sample, gold_index, sample["target_id"])
    _, gold_final = propose_and_verify(gold_view, generator)
    if found is None:
        proposal = final = parser = dict(core.NULL)
    else:
        routed_view = view_for(sample, *found)
        proposal, final = propose_and_verify(routed_view, generator)
        parser = core.alias_field_parser(routed_view)
    return {"id": sample["id"], "base_id": sample["base_id"], "task": sample["task"], "group": sample["group"],
            "split": sample["split"], "placement": sample["placement"],
            "route_found": found is not None, "route_correct": found is not None and found[0] == gold_index,
            "methods": dict(zip(METHODS, (standard, proposal, final, gold_final, parser), strict=True))}


def report(records, gold, output):
    metrics = []
    for task in ("salary", "year"):
        subset = [r for r in records if r["task"] == task]
        base_ids = sorted({r["base_id"] for r in subset})
        if len(base_ids) != 16:
            raise ValueError("Expected 16 bases per task")
        indices = np.random.default_rng(2026120104).integers(0, 16, size=(2000, 16))
        for group in ("all_conditions", *sorted({r["group"] for r in subset})):
            rows = [r for r in subset if group == "all_conditions" or r["group"] == group]
            for policy in ("semantic", "strict"):
                def measure(method, row):
                    if method in ("route_correct", "route_found"):
                        return row[method]
                    return correct(row["methods"][method], gold[row["id"]], policy)

                for method in ("route_correct", "route_found", *METHODS):
                    values = {base: [measure(method, r) for r in rows if r["base_id"] == base] for base in base_ids}
                    metrics.append({
                        "task": task, "group": group, "policy": policy, "method": method,
                        "count": sum(map(sum, values.values())), "n": len(rows),
                        **stats([np.mean(values[base]) for base in base_ids], indices),
                    })
                for reference in ("standard", "gold_route_propose_verify"):
                    method = "name_route_propose_verify"
                    differences = [np.mean([int(measure(method, r)) - int(measure(reference, r))
                                            for r in rows if r["base_id"] == base]) for base in base_ids]
                    metrics.append({
                        "task": task, "group": group, "policy": policy, "method": f"{method} - {reference}",
                        "count": "", "n": len(rows), **stats(differences, indices),
                    })
    write_table(output / "metrics.csv", metrics)
    summary = [r for r in metrics if r["group"] == "all_conditions" and r["policy"] == "semantic"]
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def run(root, output, snapshot, tokenizer, source_sha, prepared, gold):
    torch, env = preflight(tokenizer, {}, reuse_parent=False)
    setup = {**env, "protocol": {**PROTOCOL, "max_calls_refresh": 16000},
             "reuse_parent": False, "bundle_sha256": source_sha}
    freeze(output / "setup.json", setup)
    # In the fresh holdout there are no authorized historical model outputs to reuse.
    model = load_model(snapshot)
    generator = Generator(model, tokenizer, output, setup, torch, SimpleNamespace(queries={}))
    from hw2_holdout_colab import engine
    engine.PROTOCOL = {**engine.PROTOCOL, "max_calls_refresh": setup["protocol"]["max_calls_refresh"]}
    records = []
    for i, item in enumerate(prepared, 1):
        records.append(decide(item, generator))
        if i % 48 == 0 or i == len(prepared):
            print(f"W4: {i}/{len(prepared)} samples, {len(generator.records)} unique calls", flush=True)
    write_json(output / "decisions.json", records)
    report(records, gold, output)
