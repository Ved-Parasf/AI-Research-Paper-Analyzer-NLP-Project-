
from __future__ import annotations

import json
import py_compile
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT.parent / "PaperLens_SciBERT_Integrated"

LABELS = ["Background", "Objective", "Method", "Result", "Other"]

SCIBERT_MODULE = '''
"""Conservative SciBERT assistance for existing BGE-ranked Phase 2 evidence.

SciBERT is trained on five abstract-sentence roles, not PaperLens's ten
research fields. It never removes evidence or changes extracted facts.
"""
import re

ROLE_HINTS = {
    "Research Problem": {"Background", "Objective"},
    "Research Objectives and Contributions": {"Objective", "Method"},
    "Methodology and Algorithms": {"Method"},
    "Experimental Setup": {"Method"},
    "Reported Results": {"Result"},
}

def _key(page, text):
    try:
        page = int(page)
    except (ValueError, TypeError):
        page = 0
    return page, re.sub(r"\\\\s+", " ", str(text or "")).strip().casefold()

def prioritize_phase2_evidence(extraction, predictions, threshold=0.75):
    """Retain BGE's top two sources and all other existing evidence.

    Confident SciBERT predictions reorder only the later candidates.
    Equations, numeric checks, source text and field values are untouched.
    """
    predictions_by_source = {}
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        label = str(prediction.get("label") or "")
        try:
            confidence = float(prediction.get("confidence") or 0)
        except (ValueError, TypeError):
            continue
        if label in {"Background", "Objective", "Method", "Result", "Other"}:
            key = _key(prediction.get("page_number"), prediction.get("passage"))
            predictions_by_source[key] = (label, confidence)

    reordered_fields = []
    fields = extraction.get("fields") or {}
    for field, allowed in ROLE_HINTS.items():
        sources = fields.get(field)
        if not isinstance(sources, list) or len(sources) < 4:
            continue

        def support(item):
            if not isinstance(item, dict):
                return 0.0
            text = item.get("text") or item.get("context") or ""
            label, confidence = predictions_by_source.get(
                _key(item.get("page_number"), text), ("", 0.0)
            )
            return confidence if label in allowed and confidence >= threshold else 0.0

        # Keep the top two original retrieval results fixed.
        # High-confidence role matches may rise from later positions,
        # but no evidence gets discarded.
        fixed = sources[:2]
        tail = list(enumerate(sources[2:]))
        ordered = sorted(tail, key=lambda pair: (-support(pair[1]), pair[0]))
        if [index for index, _ in ordered] != list(range(len(tail))):
            fields[field] = fixed + [item for _, item in ordered]
            reordered_fields.append(field)

    extraction.setdefault("scibert", {})["evidence_assistance"] = {
        "mode": "conservative reranking alongside BGE",
        "threshold": threshold,
        "reordered_fields": reordered_fields,
        "facts_modified": False,
        "evidence_removed": False,
        "note": "Five abstract-role labels are not the ten PaperLens fields.",
    }
    return extraction
'''

NEW_PHASE2_BRANCH = '''
    cloud_client = None
    cloud_status = {}
    connection_issue = ""

    # SciBERT can assist Phase 2 independently of whether Qwen is requested.
    if (use_open_model or st.session_state.get("remote_url")
            or os.getenv("PAPERLENS_REMOTE_URL")):
        try:
            cloud_client = remote_client()
            cloud_status = cloud_client.status()
        except RemoteModelError as exc:
            connection_issue = str(exc)

    # Classify existing, source-grounded evidence BEFORE generating explanations.
    if cloud_client is not None and cloud_status.get("scibert_ready"):
        try:
            classifier_result = classify_source_evidence(
                output, cloud_client, max_passages=120
            )
            output["scibert"] = classifier_result
            prioritize_phase2_evidence(
                output, classifier_result.get("predictions") or []
            )
            output.setdefault("notes", []).append(
                "Fine-tuned SciBERT assisted evidence ordering. "
                "BGE retrieval and original source checks were preserved."
            )
        except (RemoteModelError, ValueError, TypeError) as exc:
            output["scibert"]["status"] = (
                "SciBERT unavailable: " + str(exc)
            )
    elif cloud_client is not None:
        output["scibert"]["status"] = (
            "Fine-tuned SciBERT checkpoint not loaded on cloud server"
        )

    # Preserve the existing independent Qwen field explanations and safeguards.
    if use_open_model:
        if cloud_client is None or not cloud_status.get("generation_ready"):
            output["open_model"]["status"] = (
                "Unavailable: " +
                (connection_issue or "Remote Qwen has not finished loading.")
            )
            output.setdefault("diagnostics", {}).setdefault(
                "pipeline_warnings", []
            ).append(
                "Remote Qwen unavailable; original source-based extraction saved."
            )
        else:
            output = apply_open_model_interpretations(
                output, cloud_client, paper=paper
            )
            output["technologies"].update({
                key: "Original PDF evidence + remote Qwen explanation (review required)"
                for key in (
                    "Research Problem",
                    "Research Objectives and Contributions",
                    "Methodology and Algorithms",
                    "Experimental Setup",
                    "Limitations",
                    "Future Work",
                )
            })
'''

NOTEBOOK_LOADER = '''
# BGE and the trained SciBERT classifier run on cloud CPU.
# Qwen3-8B stays on the GPU. No models run on your Windows laptop.
from pathlib import Path
import zipfile
import shutil

bge = SentenceTransformer(BGE_ID, device="cpu")

SCIBERT_PACKAGE = Path("/content/paperlens_scibert_checkpoint.zip")
SCIBERT_CHECKPOINT = Path("/content/paperlens_scibert_checkpoint")

required = [
    "config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.txt",
]

if SCIBERT_PACKAGE.is_file():
    SCIBERT_CHECKPOINT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SCIBERT_PACKAGE) as archive:
        if not set(required).issubset(archive.namelist()):
            raise RuntimeError("SciBERT ZIP is missing required checkpoint files.")
        for name in required:
            with archive.open(name) as source:
                with (SCIBERT_CHECKPOINT / name).open("wb") as target:
                    shutil.copyfileobj(source, target)

scibert = None
scibert_tokenizer = None

if all((SCIBERT_CHECKPOINT / name).is_file() for name in required):
    config = json.loads(
        (SCIBERT_CHECKPOINT / "config.json").read_text()
    )
    expected = [
        "Background", "Objective", "Method", "Result", "Other"
    ]
    actual = [config["id2label"][str(i)] for i in range(5)]
    if actual != expected:
        raise RuntimeError("Checkpoint label mapping does not match training.")

    scibert_tokenizer = AutoTokenizer.from_pretrained(
        str(SCIBERT_CHECKPOINT), local_files_only=True
    )
    scibert = AutoModelForSequenceClassification.from_pretrained(
        str(SCIBERT_CHECKPOINT),
        local_files_only=True,
        use_safetensors=True,
    ).to("cpu").eval()

    # Actual model-forward test before reporting ready.
    probe = scibert_tokenizer(
        [
            "We propose a new scientific method.",
            "The experiments report improved accuracy.",
        ],
        truncation=True,
        max_length=192,
        padding=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = scibert(**probe).logits
    if tuple(logits.shape) != (2, 5) or not torch.isfinite(logits).all():
        raise RuntimeError("SciBERT inference validation failed.")
    print("Fine-tuned SciBERT loaded and verified:", actual)
else:
    print("SciBERT checkpoint not uploaded; BGE and Qwen remain available.")

print("BGE ready. Fine-tuned SciBERT ready:", scibert is not None)
'''


def select_file(folder: Path, filename: str) -> Path:
    path = Path(filename)
    for candidate in (
        folder / filename,
        folder / f"{path.stem}(1){path.suffix}",
        folder / f"{path.stem} (1){path.suffix}",
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing checkpoint file: {filename}")


def main():
    if len(sys.argv) != 2:
        raise SystemExit(
            'Usage: python integrate_scibert.py "PATH_TO_CHECKPOINT_FOLDER"'
        )

    checkpoint = Path(sys.argv[1]).expanduser().resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError("Provide the extracted checkpoint folder.")

    required = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.txt",
    ]
    located = {name: select_file(checkpoint, name) for name in required}

    config = json.loads(located["config.json"].read_text(encoding="utf-8"))
    actual_labels = [config["id2label"][str(i)] for i in range(5)]
    if actual_labels != LABELS:
        raise ValueError(f"Unexpected checkpoint labels: {actual_labels}")

    # Check weight metadata without loading the full model on the laptop.
    with located["model.safetensors"].open("rb") as handle:
        header_size = int.from_bytes(handle.read(8), "little")
        if not 0 < header_size < 8_000_000:
            raise ValueError("Invalid safetensors header.")
        header = json.loads(handle.read(header_size))
    if not any(key.endswith("classifier.weight") for key in header):
        raise ValueError("No trained classification-head weights found.")

    app_file = ROOT / "research_workspace.py"
    notebook_file = ROOT / "cloud" / "01_remote_qwen_bge_colab.ipynb"
    if not app_file.is_file() or not notebook_file.is_file():
        raise FileNotFoundError(
            "Run from the original complete PaperLens project root."
        )
    if DEST.exists():
        raise FileExistsError(
            f"{DEST} already exists. Keep it as a backup or rename it."
        )

    original_app = app_file.read_text(encoding="utf-8")
    original_nb = json.loads(notebook_file.read_text(encoding="utf-8"))

    old_import = "from workspace_ui import summary_blocks\n"
    old_branch = (
        "    if use_open_model:\n"
        "        try:\n"
        "            client = remote_client()"
    )
    start = original_app.find(
        old_branch, original_app.index("def run_phase2(")
    )
    end = original_app.find("    if use_gemini:\n", start)

    if old_import not in original_app or start < 0 or end < 0:
        raise RuntimeError(
            "Project structure differs from the uploaded version. "
            "No changes made."
        )

    revised_app = original_app.replace(
        old_import,
        old_import +
        "from workspace_scibert import prioritize_phase2_evidence\n",
        1,
    )
    # Locate again because the import insertion changes character offsets.
    start = revised_app.index(
        old_branch, revised_app.index("def run_phase2(")
    )
    end = revised_app.index("    if use_gemini:\n", start)
    revised_app = (
        revised_app[:start] +
        NEW_PHASE2_BRANCH +
        revised_app[end:]
    )

    found_loader = False
    found_classifier = False
    for cell in original_nb["cells"]:
        src = cell.get("source", "")
        content = "".join(src) if isinstance(src, list) else src
        if 'SCIBERT_CHECKPOINT = ""' in content:
            cell["source"] = NOTEBOOK_LOADER
            found_loader = True
        elif "def classify(texts_json):" in content:
            cell["source"] = content.replace(
                "max_length=256", "max_length=192"
            )
            found_classifier = True

    if not (found_loader and found_classifier):
        raise RuntimeError(
            "Expected SciBERT loading/classification cells not found. "
            "No changes made."
        )

    # Verify Python syntax before copying anything.
    compile(SCIBERT_MODULE, "workspace_scibert.py", "exec")
    compile(revised_app, "research_workspace.py", "exec")
    for cell in original_nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else source
        if not source.lstrip().startswith("!"):
            compile(source, "cloud_notebook", "exec")

    # Work in a NEW project copy. Original code and saved data remain untouched.
    shutil.copytree(
        ROOT,
        DEST,
        ignore=shutil.ignore_patterns(
            "venv", ".venv", ".git", "__pycache__",
            ".pytest_cache", "*.zip", "backup_before_*"
        ),
    )
    (DEST / "research_workspace.py").write_text(
        revised_app, encoding="utf-8"
    )
    (DEST / "workspace_scibert.py").write_text(
        SCIBERT_MODULE, encoding="utf-8"
    )
    (DEST / "cloud" / "01_remote_qwen_bge_colab.ipynb").write_text(
        json.dumps(original_nb, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    cloud_package = DEST / "cloud" / "paperlens_scibert_checkpoint.zip"
    with zipfile.ZipFile(cloud_package, "w", zipfile.ZIP_STORED) as archive:
        for name, path in located.items():
            archive.write(path, arcname=name)

    py_compile.compile(
        str(DEST / "research_workspace.py"), doraise=True
    )
    py_compile.compile(
        str(DEST / "workspace_scibert.py"), doraise=True
    )

    # A shareable source project; keep local PDFs and saved research private.
    final_zip = ROOT.parent / "PaperLens_SciBERT_Integrated.zip"
    with zipfile.ZipFile(final_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in DEST.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(DEST)
            if any(part in {
                "data", "__pycache__", ".pytest_cache", "venv", ".venv"
            } for part in relative.parts):
                continue
            archive.write(path, arcname=str(Path(DEST.name) / relative))

    print("SciBERT integration files prepared.")
    print("New project folder:", DEST)
    print("Checkpoint ZIP for Colab:", cloud_package)
    print("Complete project ZIP:", final_zip)
    print("Original PaperLens project was not modified.")
    print("Live inference must still be tested in Colab.")


if __name__ == "__main__":
    main()
