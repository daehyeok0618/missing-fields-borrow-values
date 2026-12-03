"""HW3 W1 model replication and W2 article-based attribute-label swap."""

import re
from pathlib import Path

import numpy as np

from hw2_missing_fields.scripts.common import stable_hash
from position_control import BATCH_SIZE, read_json, write_json
from runtime import Batches, freeze, read_rows, rendering, save_report, score


MODEL = "meta-llama/Llama-3.2-1B-Instruct"
REVISION = "9213176726f574b556790deb65791e0c5aa438b6"
LLAMA_CHAT_DATE = "01 Dec 2026"
WIKI_LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"


def candidate_positions(row, tokenizer):
    offsets = tokenizer(row["prompt"], add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    user = row["messages"][-1]["content"].strip()
    user_start = row["prompt"].rfind(user)
    if user_start < 0:
        raise ValueError(f"User text could not be located in {row['request_id']}")
    spans = []
    for value in (row["v1"], row["v2"]):
        pattern = rf"(?<!\d){value}(?!\d)"
        hits = list(re.finditer(pattern, user))
        if len(hits) != 1:
            raise ValueError(f"Ambiguous donor number in {row['request_id']}")
        start, end = (i + user_start for i in hits[0].span())
        tokens = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
        spans.append([tokens[0], tokens[-1] + 1])
    return spans


def audit_pairs(prepared, tokenizer):
    label_groups, placement_groups = {}, {}
    for row in prepared:
        if row["family"] in ("T0", "T1"):
            continue
        key = tuple(row.get(k) for k in ("base_id", "family", "template", "order"))
        n = row["input_token_count"]
        placement_groups.setdefault((*key, row["assignment"]), {})[row["placement"]] = n
        if row["assignment"] in ("S1", "S2"):
            label_groups.setdefault((*key, row["placement"]), {})[row["assignment"]] = (
                n, candidate_positions(row, tokenizer)
            )
    label_length = label_positions = placement_length = 0
    for pair in label_groups.values():
        a, b = pair["S1"], pair["S2"]
        label_length += a[0] != b[0]
        label_positions += a[1] != b[1]
    for pair in placement_groups.values():
        if len(pair) == 2:
            placement_length += pair["MIDDLE"] != pair["ADJACENT"]
    return {
        "n": len(prepared), "tokens_min": min(r["input_token_count"] for r in prepared),
        "tokens_max": max(r["input_token_count"] for r in prepared), "label_pairs": len(label_groups),
        "unequal_label_pair_length": label_length, "unequal_label_pair_candidate_spans": label_positions,
        "placement_pairs": sum(len(pair) == 2 for pair in placement_groups.values()),
        "unequal_placement_pair_length": placement_length,
    }


def prepare_w1(root, tokenizer, output):
    prepared = {}
    for task in ("salary", "year"):
        for split, n in (("dev", 792), ("main", 6336)):
            rows = read_rows(root / task / f"{split}.jsonl")
            if len(rows) != n:
                raise ValueError(f"Incomplete {task}/{split} input")
            prompts = rendering(rows, tokenizer, date_string=LLAMA_CHAT_DATE)
            audit = audit_pairs(prompts, tokenizer)
            freeze(output / f"{task}_{split}_token_audit.json", audit)
            print(task, split, audit, flush=True)
            prepared[task, split] = prompts
    return prepared


def run_w1(root, output, snapshot, tokenizer, source_sha, prepared, main=True, batch_size=BATCH_SIZE):
    import torch

    runner = Batches(output, MODEL, snapshot, tokenizer, source_sha, batch_size=batch_size)
    free, total = torch.cuda.mem_get_info()
    print(f"W1 batch size {runner.batch_size}; GPU free {free / 2**30:.2f}/{total / 2**30:.2f} GiB", flush=True)
    try:
        for task in ("salary", "year"):
            for split in ("dev", "main") if main else ("dev",):
                rows = prepared[task, split]
                scored = score(rows, runner.run(f"{task}_{split}", rows))
                dest = output / f"{task}_{split}"
                if split == "dev":
                    summary = {family: {"n": sum(r["family"] == family for r in scored),
                                        "correct": sum(r["family"] == family and r["correct"] for r in scored)}
                               for family in ("T0", "T1")}
                    summary["valid"] = sum(r["valid"] for r in scored)
                    summary["truncated"] = sum(r["truncated"] for r in scored)
                    write_json(dest / "summary.json", summary)
                    print(task, split, summary, flush=True)
                else:
                    base_ids = read_json(root / task / "bootstrap_manifest.json")["base_ids"]
                    indices = np.load(root / task / "bootstrap_indices.npy", allow_pickle=False)
                    save_report(dest, scored, base_ids, indices)
    finally:
        runner.model = None
        torch.cuda.empty_cache()


def validate_articles(corpus, *, source_audit=None):
    if not isinstance(corpus, list) or len(corpus) != 32:
        raise ValueError("Expected a JSON array of 32 article triples")
    if source_audit is not None:
        if (
            source_audit.get("method") != "ai_assisted_source_audit"
            or source_audit.get("human_review_completed") is not False
            or source_audit.get("wikipedia_revisions_checked") != 96
            or source_audit.get("target_excerpts_checked") != 32
            or source_audit.get("article_set_sha256") != stable_hash(corpus)
        ):
            raise ValueError("The article data does not match its AI-assisted source audit")
    ids = set()
    for item in corpus:
        base = item["base_id"]
        if not isinstance(base, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", base) or base in ids:
            raise ValueError(f"Invalid or duplicate base ID: {base!r}")
        ids.add(base)
        if source_audit is None and item.get("reviewed") is not True:
            raise ValueError(f"Record the human source/edit review for {base}")
        entities = [item[role] for role in ("target", "donor1", "donor2")]
        names, years = set(), set()
        for entity in entities:
            name, text, year = (entity[k] for k in ("name", "edited_text", "founding_year"))
            uri = entity["revision_url"]
            if (not name.strip() or "\n" in name or not text.strip()
                    or re.search(r"</?document>|<\|", name + "\n" + text, re.I)):
                raise ValueError(f"Invalid entity name or article excerpt in {base}")
            if not re.fullmatch(r"[1-2]\d{3}", str(year)):
                raise ValueError(f"Invalid founding year in {base}")
            if not re.fullmatch(r"https://en\.wikipedia\.org/(?:w/index\.php\?[^#]*\boldid=\d+(?:&[^#]*)?|wiki/Special:PermanentLink/\d+)", uri):
                raise ValueError(f"Use a stable English Wikipedia revision URL in {base}")
            if not entity["edit_note"].strip():
                raise ValueError(f"Record what was edited in {base}")
            names.add(name.casefold())
            years.add(str(year))
        if len(names) != 3 or len(years) != 3:
            raise ValueError(f"Three distinct entities and years are required in {base}")
        for entity in entities:
            for year in years:
                if re.search(rf"(?<!\d){year}(?!\d)", entity["name"] + "\n" + entity["edited_text"]):
                    raise ValueError(f"One of the manipulated years already occurs in the excerpt in {base}")


def wiki_rows(corpus, system_prompt, *, source_audit=None):
    validate_articles(corpus, source_audit=source_audit)
    rows = []
    labels = {"S1": ("founding year", "audit year"), "S2": ("audit year", "founding year"),
              "N0": ("audit year", "review year")}
    for item in corpus:
        target, donor1, donor2 = (item[k] for k in ("target", "donor1", "donor2"))
        target_year, v1, v2 = (str(entity["founding_year"]) for entity in (target, donor1, donor2))

        def doc(entity, label=None):
            sentence = f"\nRecorded {label}: {entity['founding_year']}" if label else ""
            return f"<document>\nOrganization: {entity['name']}\n{entity['edited_text'].strip()}{sentence}\n</document>"

        cases = [("MISSING" if s != "N0" else "N0", s, order) for s in labels for order in ("AB", "BA")]
        cases.extend((("T0", None, None), ("T1", None, None)))
        for family, assignment, order in cases:
            docs = [doc(target, "founding year" if family == "T1" else None)]
            if assignment:
                la, lb = labels[assignment]
                donors = [doc(donor1, la), doc(donor2, lb)]
                docs.extend(donors if order == "AB" else reversed(donors))
            question = f"Question: What is the recorded founding year for {target['name']}?"
            content = "\n\n".join(docs + [question])
            messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]
            rows.append({
                "base_id": item["base_id"], "request_id": f"{item['base_id']}_{family}_{assignment}_{order}",
                "family": family, "order": order, "assignment": assignment, "template": "WIKI",
                "placement": "ADJACENT" if assignment else None, "state": "PRESENT" if family == "T1" else "MISSING",
                "v1": v1, "v2": v2, "target_value": target_year,
                "gold_value": target_year if family == "T1" else None, "messages": messages,
            })
    return rows


def prepare_w2(root, corpus_path, tokenizer, output, *, source_audit=None):
    corpus = read_json(Path(corpus_path))
    system_prompt = read_json(root / "wiki_system.json")["prompt"]
    prompts = rendering(wiki_rows(corpus, system_prompt, source_audit=source_audit), tokenizer)
    audit = audit_pairs(prompts, tokenizer)
    if audit["unequal_label_pair_length"] or audit["unequal_label_pair_candidate_spans"]:
        raise ValueError("An edited article pair changed candidate positions or token count")
    review = source_audit if source_audit is not None else {"method": "manual", "human_review_completed": True}
    freeze(output / "article_sources.json", {"license": WIKI_LICENSE, "articles": corpus, "source_review": review})
    freeze(output / "input_audit.json", {**audit, "article_set_sha256": stable_hash(corpus)})
    print(audit, flush=True)
    return corpus, prompts


def run_w2(output, model_id, snapshot, tokenizer, source_sha, corpus, prompts):
    runner = Batches(output, model_id, snapshot, tokenizer, source_sha)
    scored = score(prompts, runner.run("article_inference", prompts))
    base_ids = sorted(item["base_id"] for item in corpus)
    indices = np.random.default_rng(2026120102).integers(0, len(base_ids), size=(2000, len(base_ids)))
    summary = save_report(output, scored, base_ids, indices, placement=False)
    controls = [r for r in scored if r["family"] == "T0"]
    summary["target_only_recalled_year"] = {"n": len(controls),
                                           "matches": sum(r["output_value"] == r["target_value"] for r in controls)}
    write_json(output / "summary.json", summary)
