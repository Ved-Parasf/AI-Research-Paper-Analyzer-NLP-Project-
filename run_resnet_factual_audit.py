
from pathlib import Path
import csv
import getpass
import json
import os

from evaluate_qwen_phase3 import (
    read_summary,
    read_paper,
    factual_consistency,
)
from workspace_open_models import RemoteModelClient

ROOT = Path(__file__).resolve().parent

summary_path = ROOT / (
    "data/summaries_phase3_abstractive/"
    "1e0651b6810e_04ed525783ae_"
    "20261117T185347646295Z_phase3_scientific.json"
)

paper_path = ROOT / "data/processed/1e0651b6810e.json"

output_dir = ROOT / "phase3_evaluation_resnet"

for path in (summary_path, paper_path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file missing: {path}")

summary_json = json.loads(summary_path.read_text(encoding="utf-8"))
paper = read_paper(paper_path)

# Protect against evaluating a summary against the wrong PDF.
summary_id = summary_json.get("paper_id")
paper_id = paper.get("paper_id")

if summary_id and paper_id and summary_id != paper_id:
    raise ValueError(
        "The summary and Phase 1 JSON belong to different papers."
    )

summary = read_summary(summary_path)

print("Summary word count:", len(summary.split()))
print("Original PDF pages:", len(paper["pages"]))

url = (
    os.getenv("PAPERLENS_REMOTE_URL")
    or input("Enter your Qwen Gradio HTTPS URL: ").strip()
)

username = (
    os.getenv("PAPERLENS_REMOTE_USER")
    or input("Enter your Qwen username: ").strip()
)

password = (
    os.getenv("PAPERLENS_REMOTE_PASSWORD")
    or getpass.getpass("Enter your Qwen password: ")
)

client = RemoteModelClient(
    url=url,
    username=username,
    password=password,
)

print("\nChecking Qwen connection...")
status = client.status()

if not status.get("generation_ready"):
    raise RuntimeError(
        "Your remote Qwen model is not ready. "
        "Start the Colab model server first."
    )

output_dir.mkdir(parents=True, exist_ok=True)

print("\nStarting factual consistency evaluation...")

facts = factual_consistency(
    summary,
    paper,
    client,
    output_dir,
)

if not facts:
    raise RuntimeError("No summary claims were available for evaluation.")

# Add factual results to the previous ROUGE/BERTScore report.
report_path = output_dir / "evaluation_results.json"

if report_path.exists():
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["paper_file"] = str(paper_path)
    report["factual_consistency"] = facts
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

# Update the existing metrics CSV without recalculating similarity.
metrics_path = output_dir / "evaluation_metrics.csv"

if metrics_path.exists():
    with metrics_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])

    updates = {
        "automated_supported_rate": facts["automated_supported_rate"],
        "total_claims": facts["total_claims"],
        "review_required_claims": facts["review_required_claims"],
    }

    for key in updates:
        if key not in fields:
            fields.append(key)

    for row in rows:
        row.update(updates)

    with metrics_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

print("\n========== FACTUAL EVALUATION ==========")

for name, value in facts.items():
    if name != "interpretation":
        print(f"{name}: {value}")

print("\nResults saved in:", output_dir)
print("Factual claim audit: factual_claim_audit.csv")
