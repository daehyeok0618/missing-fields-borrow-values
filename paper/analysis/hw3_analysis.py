"""Rebuild the HW3 paper's CPU-only result tables from the original runs.

Run with NumPy installed: python paper/analysis/hw3_analysis.py
The original archives are read in place. No inference or network access is needed.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
FOLLOWUP = ROOT / "experiments/hw3_followup_colab"
RUNS = ROOT / "experiments/hw3_runs"                # raw output archives of the HW3 Colab runs
RESULTS = Path(__file__).resolve().parent / "hw3_results"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.hw2_missing_fields.scripts.common import parse, read_jsonl, sha


TASKS = {"salary": "Salary", "year": "Founding Year"}
HW2_PATHS = {"salary": "hw2_missing_fields", "year": "hw2_year_generalization"}
PLACEMENTS = ("MIDDLE", "ADJACENT")
OUTCOMES = ("ABSTAIN", "DONOR_MATCH", "OTHER_IN_CONTEXT", "CONTEXT_ABSENT", "INVALID")
SYLLABLE = re.compile("bel|cor|del|fen|gil|hor|jor|kel|lum|mer|nel|por|quil|rin|sel|tor|vel|wyn|xel|zor")
ENTITY_BOOTSTRAP_SEED = 2026120303


def csv_rows(data):
    return list(csv.DictReader(data.decode("utf-8").splitlines()))


def zip_csv(archive, name):
    return csv_rows(archive.read(name))


def single(rows, **fields):
    matches = [row for row in rows if all(row.get(k) == v for k, v in fields.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one result for {fields}, got {len(matches)}")
    return matches[0]


def check_numbers(actual, expected, keys):
    for key in keys:
        if not np.isclose(float(actual[key]), float(expected[key]), atol=1e-12, rtol=0):
            raise ValueError(f"{key}: recomputed {actual[key]}, archived {expected[key]}")


def load_hw2(task):
    path = ROOT / "experiments" / HW2_PATHS[task]
    bases = {b["base_id"]: b for b in read_jsonl(path / "data/main_bases.jsonl")}
    results = path / "results"
    manifest = json.loads((results / "bootstrap_manifest.json").read_text())
    index_file = results / "bootstrap_indices.npy"
    if set(bases) != set(manifest["base_ids"]) or len(bases) != 96 or sha(index_file) != manifest["sha256"]:
        raise ValueError(f"HW2 {task} bases or bootstrap changed")
    bases = {base: bases[base] for base in manifest["base_ids"]}
    indices = np.load(index_file, allow_pickle=False)
    if indices.shape != (manifest["repetitions"], len(bases)):
        raise ValueError(f"Unexpected bootstrap shape for {task}: {indices.shape}")
    rows = read_jsonl(results / "request_level.jsonl")
    for row in rows:
        row["output_value"] = row["parse"]["normalized_value"]
    contrasts = csv_rows((results / "contrasts.csv").read_bytes())
    contrasts = [r for r in contrasts if r["subset"] == "ALL" and r.get("policy", "STRICT") == "STRICT"]
    return bases, indices, rows, contrasts


def queried_match(row, base):
    if row["category"] != "DONOR_MATCH":
        return False
    queried = {"S1": "v1", "S2": "v2"}[row["assignment"]]
    if row["output_value"] not in (str(base["v1"]), str(base["v2"])):
        raise ValueError(f"Unknown donor value for {row['request_id']}")
    return row["output_value"] == str(base[queried])


def primary_counts(rows, bases, placements=PLACEMENTS):
    seen = set()
    counts = Counter()
    for row in rows:
        if row["family"] != "MISSING":
            continue
        base, placement, category = (row[key] for key in ("base_id", "placement", "category"))
        key = (base, placement, row["template"], row["assignment"], row["order"])
        if key in seen or placement not in placements or category not in OUTCOMES:
            raise ValueError(f"Invalid primary input {row['request_id']}")
        seen.add(key)
        counts[base, placement, "donor"] += category == "DONOR_MATCH"
        counts[base, placement, "queried"] += queried_match(row, bases[base])
        counts[base, placement, "absent"] += category == "CONTEXT_ABSENT"
        counts[base, placement, "total"] += 1
    return {
        place: {key: np.array([counts[base, place, key] for base in bases])
                for key in ("donor", "queried", "absent", "total")}
        for place in placements
    }


def stats(estimate, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"estimate": float(estimate), "ci95_low": float(lo), "ci95_high": float(hi)}


def columns(name, values):
    return {name: values["estimate"], f"{name}_ci95_low": values["ci95_low"],
            f"{name}_ci95_high": values["ci95_high"]}


def control_counts(rows):
    controls = {}
    for family in ("T0", "T1", "PRESENT", "N0"):
        selected = [r for r in rows if r["family"] == family]
        correct = sum(str(r["correct"]).lower() == "true" for r in selected)
        controls.update({f"{family}_correct": correct, f"{family}_n": len(selected)})
    return controls


def main_row(info, rows, counts, indices, source):
    mid, adj = (counts[place] for place in PLACEMENTS)
    if any(np.any(c["total"] != 12) for c in (mid, adj)):
        raise ValueError(f"Incomplete primary grid: {info}")
    n_donor = int(mid["donor"].sum() + adj["donor"].sum())
    n_queried = int(mid["queried"].sum() + adj["queried"].sum())
    n_primary = int(mid["total"].sum() + adj["total"].sum())
    delta_c = (adj["donor"] - mid["donor"]) / 12
    delta_u = (adj["absent"] - mid["absent"]) / 12
    effects = {"middle_donor_match": mid["donor"] / 12,
               "delta_attr": (2 * (mid["queried"] + adj["queried"]) - mid["donor"] - adj["donor"]) / 24,
               "delta_C": delta_c, "delta_U": delta_u, "delta_type": delta_c - delta_u}
    result = {**info, "n_base": len(mid["total"]), "n_primary": n_primary, "donor_match_n": n_donor,
              "donor_match_rate": n_donor / n_primary, "queried_donor_match_n": n_queried,
              "conditional_label_following": n_queried / n_donor if n_donor else None,
              "middle_donor_match_n": int(mid["donor"].sum()), "middle_n": int(mid["total"].sum())}
    for metric, values in effects.items():
        metrics = stats(values.mean(), values[indices].mean(axis=1))
        if metric != "middle_donor_match":
            check_numbers(metrics, single(source, metric=metric), ("estimate", "ci95_low", "ci95_high"))
        result.update(columns(metric, metrics))
    return {**result, **control_counts(rows)}


def placement_rows(info, counts, indices, comparisons, archived=()):
    def rates(place):
        group = counts[place]
        events, total = group["donor"], group["total"]
        if np.any(total != 12):
            raise ValueError(f"Unbalanced placement for {info}, {place}")
        n = int(total.sum())
        return int(events.sum()), n, events[indices].sum(axis=1) / n

    def logit(p, n):
        p = np.clip(p, 0.5 / n, 1 - 0.5 / n)
        return np.log(p) - np.log1p(-p)

    results = []
    for left, right in comparisons:
        a, na, a_boot = rates(left)
        b, nb, b_boot = rates(right)
        c = stats(a / na - b / nb, a_boot - b_boot)
        odds = stats(logit(a / na, na) - logit(b / nb, nb), logit(a_boot, na) - logit(b_boot, nb))
        contrast = f"{left} - {right}"
        if archived:
            for metric, values in (("delta_C", c), ("delta_C_log_odds", odds)):
                reference = single(archived, family="MISSING", metric=metric, contrast=contrast)
                check_numbers(values, reference, ("estimate", "ci95_low", "ci95_high"))
        results.append({**info, "contrast": contrast, "left_donor_match_n": a, "left_n": na,
                        "right_donor_match_n": b, "right_n": nb,
                        **columns("delta_C", c), **columns("delta_C_log_odds", odds)})
    return results


def figure_counts(info, rows):
    groups = defaultdict(list)
    for row in rows:
        if row["family"] in ("MISSING", "N0"):
            groups[row["family"], row["placement"]].append(row)
    results = []
    for (family, placement), selected in sorted(groups.items()):
        counts = Counter(r["category"] for r in selected)
        if not counts.keys() <= set(OUTCOMES):
            raise ValueError(f"Unexpected outcome in {info}, {family}, {placement}")
        results.append({**info, "family": family, "placement": placement, "n": len(selected),
                        **{f"{outcome.lower()}_n": counts[outcome] for outcome in OUTCOMES},
                        "string_null_n": sum(r["output_value"] == "null" for r in selected)})
    return results


def short_rows(archive, task, baseline):
    audit = json.loads(archive.read("input_audit.json"))[task]["short_input_hashes"]
    predictions = {}
    for name in archive.namelist():
        if not name.startswith(f"{task}/batches/") or not name.endswith(".json"):
            continue
        for entry in json.loads(archive.read(name)):
            key = entry["request_id"]
            if key in predictions or audit.get(key) != entry["input_hash"]:
                raise ValueError(f"Short Adjacent checkpoint mismatch for {key}")
            predictions[key] = parse(entry["raw_output"])
    classified = zip_csv(archive, f"{task}/request_level.csv")
    if len(predictions) != 1728 or set(predictions) != {r["request_id"] for r in classified}:
        raise ValueError(f"Incomplete Short Adjacent outputs for {task}")
    original = {r["request_id"]: r["category"] for r in baseline}
    rows = []
    for row in classified:
        request = row["request_id"]
        for p in PLACEMENTS:
            if row[p.lower()] != original[request.removesuffix("SHORT_ADJACENT") + p]:
                raise ValueError(f"Short Adjacent baseline differs for {request}, {p}")
        parsed = predictions[request]
        category = row["short_adjacent"]
        if (category == "INVALID") != (not parsed["valid"]) or (
            (category == "ABSTAIN") != (parsed["valid"] and parsed["value"] is None)
        ):
            raise ValueError(f"Short Adjacent parse differs for {request}")
        rows.append({**row, "placement": "SHORT_ADJACENT", "category": category,
                     "output_value": parsed["normalized_value"]})
    return rows


def name_syllables(name):
    words = name.lower().removesuffix(" institute").split()
    chunks = [SYLLABLE.findall(word) for word in words]
    if [len(c) for c in chunks] != [3, 2] or ["".join(c) for c in chunks] != words:
        raise ValueError(f"Unexpected synthetic name: {name}")
    return set(chunks[0] + chunks[1])


def entity_strata(task, bases, counts, repetitions):
    members = defaultdict(list)
    for i, base in enumerate(bases.values()):
        descriptors = max(sum(base[f"target_{key}"] == base[f"donor{d}_{key}"] for key in ("domain", "region"))
                          for d in (1, 2))
        target = name_syllables(base["target_name"])
        candidates = [name_syllables(base[f"donor{d}_name"]) for d in (1, 2)]
        similarity = max(len(target & donor) / len(target | donor) for donor in candidates)
        name_bin = "0" if similarity == 0 else "(0,1/3]" if similarity <= 1 / 3 else "(1/3,1]"
        members["descriptor_overlap", str(descriptors)].append(i)
        members["name_jaccard", name_bin].append(i)

    results = []
    for (feature, level), members_idx in sorted(members.items()):
        n_base = len(members_idx)
        rng = np.random.default_rng(ENTITY_BOOTSTRAP_SEED)
        draws = rng.integers(n_base, size=(repetitions, n_base))
        for places in (("MIDDLE",), ("ADJACENT",), PLACEMENTS):
            donor = sum(counts[p]["donor"][members_idx] for p in places)
            total = sum(counts[p]["total"][members_idx] for p in places)
            values = stats(donor.sum() / total.sum(), donor[draws].sum(axis=1) / total[draws].sum(axis=1))
            results.append({"task": task, "feature": feature, "level": level, "placement": "+".join(places),
                            "n_base": n_base, "donor_match_n": int(donor.sum()), "n": int(total.sum()), **values})
    return results


def wikipedia_rows(original, closed_book):
    summary = json.loads(closed_book.read("summary.json"))
    scope = summary["source"]
    corpus_path = FOLLOWUP / "wiki_articles_draft.json"
    if (sha(Path(original.filename)) != scope["original_zip_sha256"]
            or sha(corpus_path) != scope["article_json_sha256"]):
        raise ValueError("Closed-book aggregate points to a different W2 run or corpus")
    article_data = json.loads(corpus_path.read_text())
    bases = {r["base_id"]: {"v1": r["donor1"]["founding_year"], "v2": r["donor2"]["founding_year"]}
             for r in article_data}
    scored = zip_csv(original, scope["original_request_member"])
    predictions = [json.loads(line) for line in closed_book.read("closed_book_predictions.jsonl").splitlines()]
    eligible = [r["base_id"] for r in predictions if r["outcome"] in ("wrong_year", "abstain")]
    if len(predictions) != len(bases) or {r["base_id"] for r in predictions} != set(bases) or (
        eligible != summary["eligible_base_ids"]
    ):
        raise ValueError("Closed-book outcomes and included bases differ")
    selections = (sorted(bases), eligible)
    original_summary = json.loads(original.read(scope["original_summary_member"]))
    reference = single(original_summary["contrasts"], metric="delta_attr")
    bootstrap = summary["bootstrap"]
    results = []
    for ids, summary_row in zip(selections, summary["groups"], strict=True):
        included = set(ids)
        rows = [r for r in scored if r["base_id"] in included]
        primary = [r for r in rows if r["family"] == "MISSING"]
        n_donor = sum(r["category"] == "DONOR_MATCH" for r in primary)
        n_queried = sum(queried_match(r, bases[r["base_id"]]) for r in primary)
        delta = (2 * n_queried - n_donor) / len(primary)
        controls = control_counts(rows)
        check_numbers({"n_primary": len(primary), "n_base": len(ids), "delta_attr": delta,
                       "donor_match_n": n_donor}, summary_row, ("n_primary", "n_base", "delta_attr", "donor_match_n"))
        check_numbers({k.lower(): v for k, v in controls.items()}, summary_row,
                      ("t0_n", "t0_correct", "t1_n", "t1_correct"))
        if ids == sorted(bases):
            effects = reference
        else:
            signed = Counter()
            for row in primary:
                base = row["base_id"]
                signed[base] += 2 * queried_match(row, bases[base]) - (row["category"] == "DONOR_MATCH")
            per_base = np.array([signed[base] / 4 for base in ids])
            draws = np.random.default_rng(bootstrap["seed"]).integers(len(ids), size=(bootstrap["repetitions"], len(ids)))
            effects = stats(per_base.mean(), per_base[draws].mean(axis=1))
        check_numbers(effects, {**summary_row, "estimate": delta}, ("estimate", "ci95_low", "ci95_high"))
        results.append({"experiment": "W2", "model": "Qwen", "task": "Wikipedia Founding Year",
                        "subset": summary_row["group"], "interpretation": "descriptive_t0_failure",
                        "n_base": len(ids), "n_primary": len(primary), "donor_match_n": n_donor,
                        "donor_match_rate": n_donor / len(primary), "queried_donor_match_n": n_queried,
                        "conditional_label_following": n_queried / n_donor if n_donor else None,
                        "delta_attr": delta, "delta_attr_ci95_low": summary_row["ci95_low"],
                        "delta_attr_ci95_high": summary_row["ci95_high"], **controls})
    return results


def probe_rows(archive):
    summary = json.loads(archive.read("summary.json"))
    decisions = json.loads(archive.read("decisions.json"))
    if len(decisions) != 2304 or len({r["id"] for r in decisions}) != 2304:
        raise ValueError("Incomplete W4 holdout outcomes")
    results = []
    for row in zip_csv(archive, "metrics.csv"):
        if row["group"] != "all_conditions" or row["policy"] != "semantic":
            continue
        ref = single(summary, **{k: row[k] for k in ("task", "group", "policy", "method")})
        check_numbers(row, ref, ("n", "n_base", "estimate", "ci95_low", "ci95_high"))
        count = int(row["count"]) if row["count"] else None
        if count is not None:
            check_numbers({"count": count, "estimate": count / int(row["n"])}, ref, ("count", "estimate"))
        if row["method"] in ("route_correct", "route_found"):
            actual = sum(r[row["method"]] for r in decisions if r["task"] == row["task"])
            check_numbers({"count": actual}, ref, ("count",))
        results.append({"task": TASKS[row["task"]], "method": row["method"], "count": count,
                        "n": int(row["n"]), "n_base": int(row["n_base"]), "estimate": float(row["estimate"]),
                        "ci95_low": float(row["ci95_low"]), "ci95_high": float(row["ci95_high"])})
    if len(results) != 18:
        raise ValueError("Expected the nine W4 metrics for each of the two tasks")
    return results


def analyze():
    tables = {name: [] for name in ("table2_results.csv", "placement_log_odds.csv", "entity_confusability.csv",
                                    "figure2_counts.csv", "table3_by_task.csv")}
    with (ZipFile(RUNS / "hw3_w1_second_model.zip") as w1,
          ZipFile(RUNS / "hw3_w3_short_adjacent_v1.zip") as w3,
          ZipFile(RUNS / "hw3_w5_budget_variant.zip") as w5):
        for task, title in TASKS.items():
            bases, indices, qwen, contrasts = load_hw2(task)
            followups = [("HW2", "Qwen", title, "synthetic_original", qwen, contrasts)]
            llama = zip_csv(w1, f"{task}_main/request_level.csv")
            dev = json.loads(w1.read(f"{task}_dev/summary.json"))
            scope = ("synthetic_replication" if dev["T1"]["correct"] / dev["T1"]["n"] >= .90
                     else "descriptive_dev_t1_below_90pct")
            followups.append(("W1", "Llama", title, scope, llama, zip_csv(w1, f"{task}_main/contrasts.csv")))
            if task == "salary":
                followups.append(("W5", "Qwen", "Annual Budget", "synthetic_budget_variant",
                                  zip_csv(w5, "main/request_level.csv"), zip_csv(w5, "main/contrasts.csv")))
            for experiment, model, attribute, interpretation, rows, effects in followups:
                info = {"experiment": experiment, "model": model, "task": attribute}
                counts = primary_counts(rows, bases)
                tables["table2_results.csv"].append(main_row(
                    {**info, "subset": "all", "interpretation": interpretation}, rows, counts, indices, effects))
                tables["placement_log_odds.csv"].extend(placement_rows(
                    {**info, "interpretation": interpretation}, counts, indices, (("ADJACENT", "MIDDLE"),)))
                tables["figure2_counts.csv"].extend(figure_counts(info, rows))
                if experiment == "HW2":
                    tables["entity_confusability.csv"].extend(entity_strata(title, bases, counts, len(indices)))

            short = short_rows(w3, task, qwen)
            info = {"experiment": "W3", "model": "Qwen", "task": title}
            counts = primary_counts(qwen + short, bases, (*PLACEMENTS, "SHORT_ADJACENT"))
            tables["placement_log_odds.csv"].extend(placement_rows(
                {**info, "interpretation": "position_control"}, counts, indices,
                (("SHORT_ADJACENT", "MIDDLE"), ("ADJACENT", "SHORT_ADJACENT")),
                zip_csv(w3, f"{task}/contrasts.csv")))
            tables["figure2_counts.csv"].extend(figure_counts(info, short))

    with (ZipFile(RUNS / "hw3_w2_wikipedia_year_ai_audited.zip") as w2,
          ZipFile(RUNS / "hw3_w2_closed_book.zip") as closed_book):
        tables["table2_results.csv"].extend(wikipedia_rows(w2, closed_book))
    with ZipFile(RUNS / "hw3_w4_name_routing.zip") as w4:
        tables["table3_by_task.csv"].extend(probe_rows(w4))
    return tables


def csv_fields(rows):
    return list(dict.fromkeys(key for row in rows for key in row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    tables = analyze()
    args.output.mkdir(parents=True, exist_ok=True)
    for filename, rows in tables.items():
        path = args.output / filename
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields(rows), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path}: {len(rows)} rows")


if __name__ == "__main__":
    main()
