"""Build the self-contained W3 Colab notebook from verified HW2 release artifacts."""

import argparse
import base64
import hashlib
import importlib.util
import io
import itertools
import json
import tarfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1] / "missing-fields-borrow-values" / "experiments"
TASKS = {"salary": "hw2_missing_fields", "year": "hw2_year_generalization"}
EXPECTED_COUNTS = {"salary": (104, 288), "year": (1102, 849)}
POSITIONS = ("MIDDLE", "ADJACENT")
INPUT = "data/main_requests.jsonl"
RESULTS = "results/request_level.jsonl"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def read_verified(root, relative_path, expected):
    data = (root / relative_path).read_bytes()
    if sha(data) != expected:
        raise ValueError(f"HW2 source hash mismatch: {root / relative_path}")
    return data


def key(row):
    return tuple(row[field] for field in ("base_id", "template", "assignment", "order"))


def selected(data):
    rows = (json.loads(line) for line in io.BytesIO(data))
    pairs = {}
    for row in rows:
        if row["family"] not in {"MISSING", "N0"}:
            continue
        item = key(row) + (row["placement"],)
        if item in pairs:
            raise ValueError(f"Duplicate row: {item}")
        pairs[item] = row
    return pairs


def collect_task(root, task):
    completion = json.loads((root / "completion_manifest.json").read_text())
    lock_rel = f"runs/{completion['run_id']}/protocol_lock.json"
    lock = json.loads(read_verified(root, lock_rel, completion["protocol_lock_sha256"]))
    artifacts = completion["artifacts"]
    scoring_path = "scripts/common.py"
    read_verified(root, scoring_path, lock["hashes"][scoring_path])
    spec = importlib.util.spec_from_file_location(task, root / scoring_path)
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    requests = selected(read_verified(root, INPUT, lock["hashes"][INPUT]))
    results = selected(read_verified(root, RESULTS, artifacts[RESULTS]))
    bootstrap_files = {}
    for filename in ("bootstrap_manifest.json", "bootstrap_indices.npy"):
        rel = f"results/{filename}"
        bootstrap_files[filename] = read_verified(root, rel, artifacts[rel])
    base_ids = json.loads(bootstrap_files["bootstrap_manifest.json"])["base_ids"]
    keys = list(itertools.product(base_ids, ("KV", "PROSE", "BULLET"), ("S1", "S2", "N0"), ("AB", "BA")))
    full_keys = {k + (p,) for k in keys for p in POSITIONS}
    if len(base_ids) != 96 or requests.keys() != full_keys or results.keys() != full_keys:
        raise ValueError(f"Incomplete HW2 input or result grid: {task}")
    compact = []
    for k in keys:
        middle = requests[k + ("MIDDLE",)]
        hw2 = {}
        for placement in POSITIONS:
            item = k + (placement,)
            req, out = requests[item], results[item]
            parsed = common.parse(out["raw_output"])
            if (req["request_id"] != out["request_id"] or req["input_hash"] != out["input_hash"]
                    or common.stable_hash(req["messages"]) != req["input_hash"]
                    or parsed != out["parse"] or common.classify(req, parsed) != out["category"]):
                raise ValueError(f"HW2 input, response, and classification mismatch: {item}")
            hw2[placement] = {name: out[name] for name in ("request_id", "input_hash", "raw_output", "category")}
        retained = ("request_id", "base_id", "template", "assignment", "order", "family",
                    "state", "v1", "v2", "messages", "input_token_count")
        compact.append({
            **{name: middle[name] for name in retained},
            "middle_donor_start": min(middle["token_spans"][d][0] for d in ("donor1", "donor2")),
            "middle_query_distance": middle["donor_query_distance"],
            "hw2": hw2,
        })
    if tuple(sum(row["family"] == "MISSING" and row["hw2"][p]["category"] == "DONOR_MATCH"
                 for row in compact) for p in POSITIONS) != EXPECTED_COUNTS[task]:
        raise ValueError(f"Unexpected published donor counts: {task}")
    provenance = {
        "hw2_run": completion["run_id"],
        "hw2_protocol_sha256": completion["protocol_lock_sha256"],
        "hw2_requests_sha256": lock["hashes"][INPUT],
        "hw2_results_sha256": artifacts[RESULTS],
        "short_requests": len(compact),
    }
    return {**bootstrap_files, "pairs.jsonl": b"".join(map(json_bytes, compact))}, provenance


def bundle():
    source = {
        "position_control.py": (HERE / "position_control.py").read_bytes(),
        "hw2_missing_fields/scripts/common.py": (RELEASE / TASKS["salary"] / "scripts/common.py").read_bytes(),
    }
    provenance = {}
    for task, directory in TASKS.items():
        files, provenance[task] = collect_task(RELEASE / directory, task)
        source.update({f"{task}/{name}": data for name, data in files.items()})
    source["manifest.json"] = json_bytes({
        "experiment": "hw3_w3_short_adjacent_v1",
        "hw2_baselines": provenance,
        "files": {name: sha(data) for name, data in source.items()},
    })
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:xz") as tar:
        for name, data in sorted(source.items()):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))
    return archive.getvalue()


def cell(identifier, source, kind="code"):
    source = source.strip() + "\n"
    data = {"id": identifier, "cell_type": kind, "source": source.splitlines(keepends=True), "metadata": {}}
    if kind == "code":
        compile(source, identifier, "exec")
        data.update(execution_count=None, outputs=[])
    return data


def build(output):
    if output.exists() and any(c.get("execution_count") is not None or c.get("outputs")
                               for c in json.loads(output.read_text())["cells"]):
        raise ValueError("Choose a different output path to preserve the executed notebook")
    archive = bundle()
    cells = [
        cell("intro", """
# HW3 W3 · Donor 위치 대조

웹 Colab에 이 노트북을 업로드하고 **T4 GPU → Run all**을 선택합니다. 코드와 입력, 비교에 필요한 HW2 응답이 내장되어 있습니다.

- Qwen2.5-1.5B-Instruct의 기존 revision·FP16·greedy 설정으로 Salary와 Founding Year를 각각 1,728개씩 실행합니다.
- 새 `Short Adjacent`는 `Middle`에서 마지막 중립 배경만 뺀 조건입니다. 제거 전후 donor의 절대 토큰 위치와 토큰 ID를 감사합니다.
- 주 비교는 `Short Adjacent − Middle`의 donor-match 비율 차이입니다. `N0`, 라벨별 donor-match, context-absent, log-odds 및 기존 Adjacent 대조도 저장합니다. 구간은 기존 96개 base와 2,000개 bootstrap draw를 재사용합니다.
- 새 조건은 donor의 위치를 고정하면서 질문 거리와 전체 입력 길이를 함께 줄입니다.
- Drive 보관은 설정 셀에서 선택할 수 있습니다. 같은 실행 설정으로 재시작하면 저장된 배치부터 이어집니다. 한 결과 폴더에는 한 세션씩 실행합니다.
""", "markdown"),
        cell("settings", """
from pathlib import Path

USE_DRIVE = False
RUN_TASKS = ("salary", "year")
BUNDLE_ROOT = Path("/content/hw3_w3_bundle")
RESULT_DIR = Path("/content/hw3_w3_short_adjacent_v1")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RESULT_DIR = Path("/content/drive/MyDrive/hw3_w3_short_adjacent_v1")
"""),
        cell("setup", """
import subprocess
import sys

gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True
).strip()
print(gpu)
if "T4" not in gpu:
    print("This run will use a different GPU than HW2. The GPU name is recorded with the results.")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==4.57.6", "tokenizers==0.22.2", "accelerate>=1,<2"], check=True)
"""),
        cell("restore", f"""
import base64
import hashlib
import io
import json
import sys
import tarfile

archive = base64.b64decode({base64.b64encode(archive).decode()!r})
if hashlib.sha256(archive).hexdigest() != {sha(archive)!r}:
    raise RuntimeError("Embedded bundle hash mismatch")
BUNDLE_ROOT.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(archive), mode="r:xz") as tar:
    tar.extractall(BUNDLE_ROOT, filter="data")
manifest = json.loads((BUNDLE_ROOT / "manifest.json").read_text())
for name, expected in manifest["files"].items():
    if hashlib.sha256((BUNDLE_ROOT / name).read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Bundle member hash mismatch: {{name}}")
sys.path.insert(0, str(BUNDLE_ROOT))
print(manifest["hw2_baselines"])
"""),
        cell("audit", """
from huggingface_hub import snapshot_download
import position_control as w3

if not RUN_TASKS or not set(RUN_TASKS).issubset(w3.TASKS) or len(set(RUN_TASKS)) != len(RUN_TASKS):
    raise ValueError("Choose salary, year, or both")
model_path = Path(snapshot_download(
    w3.MODEL, revision=w3.REVISION,
    allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"],
))
if model_path.name != w3.REVISION:
    raise RuntimeError("Model revision mismatch")
tokenizer = w3.load_tokenizer(model_path)
prepared = {task: w3.prepare(w3.dataset(BUNDLE_ROOT, task), tokenizer) for task in RUN_TASKS}
audit = {}
for task, rows in prepared.items():
    if len(rows) != manifest["hw2_baselines"][task]["short_requests"]:
        raise RuntimeError("Unexpected number of audited short inputs")
    audit[task] = {
        "requests": len(rows),
        "min_tokens": min(row["input_token_count"] for row in rows),
        "max_tokens": max(row["input_token_count"] for row in rows),
        "donor_start_shift": 0,
        "short_donor_query_gap": 0,
        "short_input_hashes": {row["request_id"]: row["input_hash"] for row in rows},
    }
    print(task, len(rows), "audited", audit[task]["min_tokens"], "to", audit[task]["max_tokens"], "tokens")
bundle_record = RESULT_DIR / "bundle_manifest.json"
if bundle_record.exists():
    if w3.read_json(bundle_record) != manifest:
        raise RuntimeError("Existing results belong to a different bundle")
else:
    w3.write_json(bundle_record, manifest)
audit_path = RESULT_DIR / "input_audit.json"
combined_audit = w3.read_json(audit_path) if audit_path.exists() else {}
for task, result in audit.items():
    if task in combined_audit and combined_audit[task] != result:
        raise RuntimeError(f"Existing input audit differs: {task}")
    combined_audit[task] = result
w3.write_json(audit_path, combined_audit)
"""),
        cell("run", """
w3.run(BUNDLE_ROOT, RESULT_DIR, model_path, tokenizer, prepared)
"""),
        cell("download", """
import shutil
from google.colab import files

zip_path = shutil.make_archive(str(Path("/content") / RESULT_DIR.name), "zip", RESULT_DIR)
print("Result archive:", zip_path)
files.download(zip_path)
"""),
    ]
    notebook = {
        "nbformat": 4, "nbformat_minor": 5, "cells": cells,
        "metadata": {
            "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        },
    }
    output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "hw3_position_control_colab.ipynb")
    build(parser.parse_args().output)
