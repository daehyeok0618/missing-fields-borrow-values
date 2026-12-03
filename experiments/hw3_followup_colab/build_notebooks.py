"""Build the W1, W2, W4, and W5 Colab notebooks from the HW2 release and frozen inputs."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile


HERE = Path(__file__).resolve().parent
RELEASE = HERE.parents[1] / "missing-fields-borrow-values" / "experiments"
TASKS = {"salary": "hw2_missing_fields", "year": "hw2_year_generalization"}
QWEN = ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
LLAMA = ("meta-llama/Llama-3.2-1B-Instruct", "9213176726f574b556790deb65791e0c5aa438b6")
NAMES = {"w1": "second_model", "w2": "wikipedia_year", "w4": "name_routing", "w5": "budget_variant"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def verified(path, digest):
    data = path.read_bytes()
    if sha(data) != digest:
        raise ValueError(f"Modified HW2 source: {path}")
    return data


def frozen_protocol(root):
    completion = json.loads((root / "completion_manifest.json").read_text())
    lock = json.loads(verified(root / "runs" / completion["run_id"] / "protocol_lock.json",
                               completion["protocol_lock_sha256"]))
    return completion, lock


def collect_extraction_inputs(tasks):
    files = {}
    fields = ("request_id", "base_id", "family", "state", "template", "assignment", "order", "placement",
              "gold_value", "target_value", "v1", "v2", "messages")
    for task, directory in tasks.items():
        root = RELEASE / directory
        completion, lock = frozen_protocol(root)
        for split in ("dev", "main"):
            path = f"data/{split}_requests.jsonl"
            lines = io.BytesIO(verified(root / path, lock["hashes"][path]))
            rows = [{field: row[field] for field in fields} for row in map(json.loads, lines)]
            files[f"{task}/{split}.jsonl"] = b"".join(map(encoded, rows))
        for name in ("bootstrap_manifest.json", "bootstrap_indices.npy"):
            rel = f"results/{name}"
            files[f"{task}/{name}"] = verified(root / rel, completion["artifacts"][rel])
    return files


def collect_w5():
    salary_root, year_root = (RELEASE / TASKS[task] for task in ("salary", "year"))
    salary_manifest, salary_lock = frozen_protocol(salary_root)
    year_manifest, year_lock = frozen_protocol(year_root)
    salary, year = (json.loads(verified(root / "config.json", lock["hashes"]["config.json"]))
                    for root, lock in ((salary_root, salary_lock), (year_root, year_lock)))
    prompt = salary["system_instruction"]
    if prompt.count("requested salary") != 1:
        raise ValueError("Unexpected HW2 Salary system instruction")
    config = {
        "system_prompt": prompt.replace("requested salary", "requested annual budget"),
        "source_sha256": salary_manifest["protocol_lock_sha256"],
        "gate_source_sha256": year_manifest["protocol_lock_sha256"],
        "abstention_aliases": year["analysis"]["abstention_aliases"],
        "gates": {k: year["gates"][k] for k in ("min_strict_valid", "min_t0_semantic_accuracy", "min_t1_accuracy")},
    }
    return {**collect_extraction_inputs({"salary": TASKS["salary"]}),
            "budget.py": (HERE / "budget.py").read_bytes(), "budget_config.json": encoded(config)}


def collect_w4(model_path):
    from transformers import AutoTokenizer

    sys.path.insert(0, str(RELEASE))
    from hw2_holdout_colab import data

    source = RELEASE / "hw2_holdout_colab"
    historical = source / "imported_runs/holdout_v1_828a82fc0e26/results/public_samples.jsonl"
    previous = [json.loads(line) for line in historical.read_bytes().splitlines()]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    data.PROTOCOL = {**data.PROTOCOL, "data_seed": 2026120103, "holdout_bases_per_task": 16,
                     "expected_holdout_inputs": 2304, "expected_holdout_bases": 32}
    samples, gold, audit = data.build_holdout(tok, previous)
    for sample in samples:
        sample["id"] = "HW3_" + sample["id"]
        sample["base_id"] = "HW3_" + sample["base_id"]
    out = {
        "probe_inputs.jsonl": b"".join(map(encoded, samples)),
        "probe_gold.json": encoded({"HW3_" + key: value for key, value in gold.items()}),
        "probe_generation.json": encoded({"previous_inputs_sha256": sha(historical.read_bytes()),
                                          "data_seed": data.PROTOCOL["data_seed"], "audit_pre_id_prefix": audit}),
    }
    for path in source.rglob("*.py"):
        if not {"tests", "imported_runs", "__pycache__"} & set(path.relative_to(source).parts):
            out[str(path.relative_to(RELEASE))] = path.read_bytes()
    return out


def archive(kind, model_path, *, w2_ai_audited=False):
    files = {
        "runtime.py": (HERE / "runtime.py").read_bytes(),
        "position_control.py": (HERE.parent / "hw3_position_control_colab/position_control.py").read_bytes(),
        "hw2_missing_fields/scripts/common.py": (RELEASE / "hw2_missing_fields/scripts/common.py").read_bytes(),
    }
    if kind == "w4":
        files.update(collect_w4(model_path))
        files["routing.py"] = (HERE / "routing.py").read_bytes()
    elif kind == "w5":
        files.update(collect_w5())
    else:
        files["extraction.py"] = (HERE / "extraction.py").read_bytes()
        if kind == "w1":
            files.update(collect_extraction_inputs(TASKS))
        else:
            config = json.loads((RELEASE / "hw2_year_generalization/config.json").read_text())
            files["wiki_system.json"] = encoded({"prompt": config["system_instruction"]})
            if w2_ai_audited:
                data = (HERE / "wiki_articles_draft.json").read_bytes()
                audit = (HERE / "wiki_articles_source_audit.json").read_bytes()
                canonical = json.dumps(json.loads(data), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                if sha(canonical.encode()) != json.loads(audit)["article_set_sha256"]:
                    raise ValueError("The W2 article data changed after the source audit")
                files.update({"wiki_articles.json": data, "wiki_articles_source_audit.json": audit})
    files["manifest.json"] = encoded({"experiment": kind, "files": {name: sha(content) for name, content in files.items()}})
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz") as tar:
        for name, content in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def cell(name, source, kind="code"):
    source = source.strip() + "\n"
    result = {"id": name, "source": source.splitlines(keepends=True), "cell_type": kind, "metadata": {}}
    if kind == "code":
        compile(source, name, "exec")
        result.update(execution_count=None, outputs=[])
    return result


INTRO = {
    "w1": """# HW3 W1 · Llama 두 번째 모델

Colab T4에서 실행합니다. 모델 셀의 숨김 입력창에 Hugging Face [Llama 저장소](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) 접근이 승인된 계정의 읽기 토큰을 입력합니다. 웹 Colab에서는 `HF_AUTH_MODE = "colab_secret"`으로 설정해 Secrets의 `HF_TOKEN`을 사용할 수 있습니다.

- HW2 Salary와 Founding Year의 입력 텍스트를 그대로 씁니다. 개발 792개와 본 실험 6,336개를 task마다 실행합니다.
- Llama 채팅 템플릿과 토크나이저로 다시 렌더링하고 라벨쌍의 길이·후보 위치 및 배치쌍 길이를 감사합니다. 차이는 결과와 함께 남깁니다.
- 기본 배치 크기는 4입니다. 시작할 때 GPU 메모리 여유를 표시하며, 배치 크기를 결과 경로와 설정 파일에 기록합니다.
- `RUN_MAIN = False`로 두면 개발만 실행합니다. `True`로 되돌리고 전체 실행하면 같은 설정의 저장된 배치를 재사용합니다.
- 기존 strict 채점과 base 단위 bootstrap으로 H1/H2와 대조군 정확도를 저장합니다.
""",
    "w2": """# HW3 W2 · Wikipedia Founding Year

사람이 원문과 편집을 확인한 기사의 **32개 triple**을 `wiki_articles.json`으로 준비합니다. 같이 제공되는 빈 템플릿에 각 base의 target, donor1, donor2 정보를 입력하고 검토한 base의 `reviewed`만 true로 둡니다.

- `edited_text`에는 사람 이름이나 설립 사실을 보완해서 쓰지 않고, 사용할 기사 발췌문을 적습니다. 각 조직의 설립연도와 이를 표현한 문구를 제거합니다. 나머지 숫자·문맥도 확인합니다. `revision_url`에는 영어 Wikipedia 영구 리비전 링크, `edit_note`에는 삭제·발췌 내역을 적습니다.
- Qwen에서 각 triple의 S1/S2 두 donor 순서, N0 두 순서, target-only T0/T1을 실행합니다. 총 256개 입력입니다.
- donor 연도와 문서 본문을 고정한 라벨쌍의 토큰 길이 및 후보 위치를 먼저 검사합니다. H1 효과·95% 구간과 T0에서 실제 연도를 답한 건수를 저장합니다.
- 기사 파생 자료에는 [CC BY-SA](https://en.wikipedia.org/wiki/Wikipedia:Reusing_Wikipedia_content) 출처와 수정 기록을 포함합니다.
""",
    "w4": """# HW3 W4 · 조직명 매칭 라우팅

Colab T4에서 실행합니다. HW2 개체와 값 조합을 제외한 새 holdout을 task당 16개 base로 동결했습니다. 총 2,304개 입력입니다.

- 라우터는 질문과 문서 본문의 조직명만 읽고 유일한 전체 이름 일치를 찾습니다. 일치가 없거나 여러 개면 기권합니다.
- 태그 없는 Standard, 이름 Route+Propose, 이름 Route+Propose+Verify, gold routing 대조군 및 schema parser를 평가합니다. Verify는 기존 Qwen verifier와 출력 제약을 사용합니다.
- task·case별 정확도와 paired base-bootstrap 구간을 저장합니다. 각 입력의 두 표현과 배치는 동일 base 안에서 함께 재표집합니다.
""",
    "w5": """# HW3 W5 · Annual Budget

웹 Colab에 이 노트북을 올리고 **T4 GPU → Run All**을 선택하세요. 데이터는 노트북에 포함되어 있고 Qwen 모델은 공개 저장소에서 받습니다.

- HW2 Salary의 조직·금액·배치·배경을 재사용합니다. 질문은 `annual budget`이고 경쟁 라벨은 `annual revenue`입니다. 두 라벨은 Qwen 토크나이저에서 길이가 같습니다. N0 대조군의 두 번째 비질문 라벨은 `annual expenses`입니다.
- KV와 BULLET에는 Founding Year와 같은 `Recorded annual budget:` 형식을 적용하고, PROSE에는 `Its recorded annual budget is …`를 사용합니다. 라벨 교환과 배치 쌍의 토큰 조건을 전체 입력에서 검사합니다.
- 개발 792개에서 형식 유효율 95% 이상, 잘림 0건, T0 의미상 기권과 T1 strict 정답 각각 90% 이상이면 본실험 6,336개를 실행합니다. 기준에 미달하면 개발 결과만 ZIP으로 저장합니다.
- `RUN_MAIN = False`로 바꾸면 개발만 실행합니다. 세션이 끊겨도 같은 설정으로 이어서 실행하려면 시작 전에 `USE_DRIVE = True`를 선택하세요. 배치 크기를 바꾸면 별도 경로를 사용합니다.
- 본실험의 MISSING 2,304개로 효과를 계산합니다. 결과 ZIP의 `main/summary.json`에 Table 2용 Middle donor-match rate, Δattr, ΔC와 base 단위 95% 신뢰구간이 저장됩니다.
""",
}


W2_AI_INTRO = """# HW3 W2 · Wikipedia Founding Year (AI 보조 출처 검증)

이 노트북에 검증한 Wikipedia 기사 32묶음과 검증 기록이 들어 있습니다. 웹 Colab에 노트북을 올리고 **T4 GPU → Run All**을 선택하세요.

- 검증 기록은 저장된 Wikipedia 리비전과 연도 96개를 대조하고 target 발췌문 32개를 확인한 AI 보조 검증입니다. 결과 ZIP의 `article_sources.json`에 검토 방식이 기록됩니다.
- Qwen으로 라벨 교환 두 조건과 두 donor 순서, N0, target-only T0/T1을 평가합니다. 총 256개 입력입니다.
- 라벨 쌍 64개의 토큰 길이와 후보 위치를 확인한 뒤 추론합니다. 효과와 base 단위 95% 신뢰구간을 결과 ZIP에 저장합니다.
"""


def notebook(kind, model_path, output, *, w2_ai_audited=False):
    if output.exists() and any(c.get("execution_count") is not None or c.get("outputs")
                               for c in json.loads(output.read_text())["cells"]):
        raise ValueError(f"Choose a fresh output to preserve the executed notebook: {output}")
    bundle = archive(kind, model_path, w2_ai_audited=w2_ai_audited)
    model, revision = LLAMA if kind == "w1" else QWEN
    name = f"hw3_{kind}_{NAMES[kind]}" + ("_ai_audited" if w2_ai_audited else "")
    run_settings = {
        "w1": 'HF_AUTH_MODE = "prompt"\nRUN_BATCH_SIZE = 4\n',
        "w2": 'ARTICLE_FILE = Path("/content/wiki_articles.json")\n',
        "w5": 'RUN_BATCH_SIZE = 16\nbatch_suffix = "" if RUN_BATCH_SIZE == 16 else f"_bs{RUN_BATCH_SIZE}"\n',
    }
    suffix = {"w1": "_bs{RUN_BATCH_SIZE}", "w5": "{batch_suffix}"}
    result_name = name + suffix.get(kind, "")
    cells = [
        cell("intro", W2_AI_INTRO if w2_ai_audited else INTRO[kind], "markdown"),
        cell("settings", f"""
from pathlib import Path
USE_DRIVE = False
RUN_MAIN = True
{run_settings.get(kind, '')}BUNDLE_ROOT = Path("/content/{name}_bundle")
RESULT_DIR = Path(f"/content/{result_name}")
if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    RESULT_DIR = Path(f"/content/drive/MyDrive/{result_name}")
"""),
        cell("install", """
import subprocess
import sys
print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], text=True))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "tokenizers==0.22.2",
                "accelerate>=1,<2", "librosa>=0.11,<1"], check=True)
"""),
        cell("restore", f"""
import base64
import hashlib
import io
import json
import sys
import tarfile
blob = base64.b64decode({base64.b64encode(bundle).decode()!r})
SOURCE_SHA = hashlib.sha256(blob).hexdigest()
if SOURCE_SHA != {sha(bundle)!r}:
    raise RuntimeError("Bundle checksum mismatch")
BUNDLE_ROOT.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(blob), mode="r:xz") as archive:
    archive.extractall(BUNDLE_ROOT, filter="data")
manifest = json.loads((BUNDLE_ROOT / "manifest.json").read_text())
for path, expected in manifest["files"].items():
    if hashlib.sha256((BUNDLE_ROOT / path).read_bytes()).hexdigest() != expected:
        raise RuntimeError("Bundle file mismatch: " + path)
sys.path.insert(0, str(BUNDLE_ROOT))
"""),
    ]
    if w2_ai_audited:
        cells.append(cell("article-source-audit", """
from extraction import validate_articles
ARTICLE_FILE = BUNDLE_ROOT / "wiki_articles.json"
SOURCE_AUDIT = json.loads((BUNDLE_ROOT / "wiki_articles_source_audit.json").read_text())
validate_articles(json.loads(ARTICLE_FILE.read_text()), source_audit=SOURCE_AUDIT)
print("32 article triples matched the archived AI-assisted source audit.")
"""))
    elif kind == "w2":
        cells.append(cell("article-upload", """
from google.colab import files
from extraction import validate_articles
if not ARTICLE_FILE.is_file():
    uploads = files.upload()
    if len(uploads) != 1:
        raise ValueError("Upload one reviewed Wikipedia JSON file")
    ARTICLE_FILE.write_bytes(next(iter(uploads.values())))
validate_articles(json.loads(ARTICLE_FILE.read_text()))
print("32 article triples passed structural validation")
"""))
    auth = """
def llama_token():
    from getpass import GetPassWarning, getpass
    from os import environ
    from warnings import catch_warnings, simplefilter

    if HF_AUTH_MODE not in ("prompt", "colab_secret"):
        raise ValueError('HF_AUTH_MODE must be "prompt" or "colab_secret"')
    value = environ.get("HF_TOKEN", "").strip()
    if value:
        return value
    if HF_AUTH_MODE == "colab_secret":
        from google.colab import userdata

        try:
            value = (userdata.get("HF_TOKEN") or "").strip()
        except (userdata.SecretNotFoundError, userdata.NotebookAccessError, userdata.TimeoutException):
            print("Colab Secrets에 접근하지 못해 숨김 입력창을 사용합니다.")
        if value:
            return value
    try:
        with catch_warnings():
            simplefilter("error", GetPassWarning)
            value = getpass("Hugging Face read token (숨김 입력): ").strip()
    except (EOFError, GetPassWarning) as error:
        raise RuntimeError("숨김 입력을 지원하는 노트북 UI에서 실행하거나 웹 Colab Secrets를 사용하세요.") from error
    if not value:
        raise ValueError("Hugging Face 읽기 토큰을 입력하세요.")
    return value


token = llama_token()
""" if kind == "w1" else "token = False"
    gated_message = ("Hugging Face의 Llama 저장소 접근 승인과 HF_TOKEN 권한을 확인하세요." if kind == "w1"
                     else "공개 Qwen 모델 저장소에 접근하지 못했습니다.")
    cells.append(cell("model", f"""
from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError
from position_control import load_tokenizer
MODEL, REVISION = {model!r}, {revision!r}
{auth}
try:
    snapshot = Path(snapshot_download(MODEL, revision=REVISION, token=token,
                                      allow_patterns=["*.json", "*.model", "*.safetensors", "merges.txt", "vocab.json"]))
except GatedRepoError as error:
    raise RuntimeError({gated_message!r}) from error
finally:
    del token
if snapshot.name != REVISION:
    raise RuntimeError("Model revision mismatch")
tokenizer = load_tokenizer(snapshot)
"""))
    settings = {
        "w1": ("from extraction import prepare_w1, run_w1",
               "prepared = prepare_w1(BUNDLE_ROOT, tokenizer, RESULT_DIR)",
               "run_w1(BUNDLE_ROOT, RESULT_DIR, snapshot, tokenizer, SOURCE_SHA, prepared, "
               "main=RUN_MAIN, batch_size=RUN_BATCH_SIZE)"),
        "w2": ("from extraction import prepare_w2, run_w2",
               "corpus, prompts = prepare_w2(BUNDLE_ROOT, ARTICLE_FILE, tokenizer, RESULT_DIR"
               + (", source_audit=SOURCE_AUDIT)" if w2_ai_audited else ")"),
               "run_w2(RESULT_DIR, MODEL, snapshot, tokenizer, SOURCE_SHA, corpus, prompts)"),
        "w4": ("from routing import cases, run",
               """prepared, gold = cases(BUNDLE_ROOT, tokenizer)
from runtime import freeze
freeze(RESULT_DIR / "data_manifest.json", json.loads((BUNDLE_ROOT / "probe_generation.json").read_text()))
print(f"Prepared {len(prepared)} fresh inputs, maximum length {max(row['length'] for row in prepared)} tokens")""",
               "run(BUNDLE_ROOT, RESULT_DIR, snapshot, tokenizer, SOURCE_SHA, prepared, gold)"),
        "w5": ("from budget import prepare_w5, run_w5",
               "prepared = prepare_w5(BUNDLE_ROOT, tokenizer, RESULT_DIR)",
               "run_w5(BUNDLE_ROOT, RESULT_DIR, snapshot, tokenizer, SOURCE_SHA, prepared, "
               "main=RUN_MAIN, batch_size=RUN_BATCH_SIZE)"),
    }
    imports, prepare, run = settings[kind]
    cells.extend((
        cell("audit", imports + "\n" + prepare),
        cell("inference", run),
        cell("download", """
import shutil
from google.colab import files
zip_path = shutil.make_archive(str(Path("/content") / RESULT_DIR.name), "zip", RESULT_DIR)
print(zip_path)
files.download(zip_path)
"""),
    ))
    b = {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": {
        "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    }}
    output.write_text(json.dumps(b, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{output}: {output.stat().st_size:,} bytes", flush=True)


def article_template():
    sample = {"name": "", "founding_year": "", "revision_url": "", "edited_text": "", "edit_note": ""}
    return [{"base_id": f"WIKI{i:02}", "reviewed": False, "target": sample, "donor1": sample, "donor2": sample}
            for i in range(1, 33)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=(*NAMES, "all"))
    parser.add_argument("--output", type=Path, help="Output notebook path for a single experiment")
    parser.add_argument("--w2-ai-audited", action="store_true", help="Embed the fixed W2 corpus and AI source audit")
    parser.add_argument("--qwen-snapshot", type=Path, default=HERE.parents[1] / ".cache/huggingface/hub" /
                        "models--Qwen--Qwen2.5-1.5B-Instruct/snapshots" / QWEN[1])
    args = parser.parse_args()
    if args.output and args.kind == "all":
        parser.error("--output requires a single experiment")
    if args.w2_ai_audited and args.kind != "w2":
        parser.error("--w2-ai-audited requires w2")
    for kind in NAMES if args.kind == "all" else (args.kind,):
        suffix = "_ai_audited" if args.w2_ai_audited else ""
        output = args.output or HERE / f"hw3_{kind}_{NAMES[kind]}{suffix}_colab.ipynb"
        notebook(kind, args.qwen_snapshot, output, w2_ai_audited=args.w2_ai_audited)
        if kind == "w2":
            template = HERE / "wiki_articles_template.json"
            if not template.exists():
                template.write_text(json.dumps(article_template(), indent=2) + "\n", encoding="utf-8")
