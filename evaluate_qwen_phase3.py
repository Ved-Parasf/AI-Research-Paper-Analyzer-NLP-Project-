
"""
PaperLens — Phase 3 Scientific Summarization Evaluation

Evaluates the existing Qwen3-8B summary using:
1. ROUGE-1, ROUGE-2, ROUGE-L
2. BERTScore Precision, Recall, F1
3. Automated PDF-grounded factual consistency

Inputs:
- Saved PaperLens Phase 3 summary JSON
- Independent human-written reference summary TXT
- Original Phase 1 processed JSON (optional but needed for factual audit)

Outputs:
- evaluation_results.json
- evaluation_metrics.csv
- factual_claim_audit.csv

The factual audit requires your existing Qwen remote connection.
It measures automated verifier agreement, not ground-truth accuracy.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
import re
from pathlib import Path


def read_summary(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() != ".json":
        text = path.read_text(encoding="utf-8-sig")
        if not text.strip():
            raise ValueError("Reference summary is empty.")
        return text.strip()

    data = json.loads(path.read_text(encoding="utf-8-sig"))

    if not isinstance(data, dict):
        raise ValueError("Invalid PaperLens JSON format.")

    overview = data.get("paper_overview") or {}

    text = (
        overview.get("summary")
        or data.get("full_summary")
        or data.get("summary")
        or ""
    )

    if not isinstance(text, str) or not text.strip():
        raise ValueError(
            "No generated summary found in the Phase 3 JSON."
        )

    return text.strip()


def read_paper(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Paper JSON not found: {path}")

    paper = json.loads(path.read_text(encoding="utf-8-sig"))

    if not isinstance(paper, dict) or not paper.get("pages"):
        raise ValueError(
            "Expected original Phase 1 JSON containing "
            "pages with cleaned_text."
        )

    return paper


def calculate_rouge(reference, generated):
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"],
        use_stemmer=True,
    )

    scores = scorer.score(reference, generated)

    return {
        "rouge1_precision": round(
            scores["rouge1"].precision, 4
        ),
        "rouge1_recall": round(
            scores["rouge1"].recall, 4
        ),
        "rouge1_f1": round(
            scores["rouge1"].fmeasure, 4
        ),
        "rouge2_f1": round(
            scores["rouge2"].fmeasure, 4
        ),
        "rougeL_f1": round(
            scores["rougeL"].fmeasure, 4
        ),
    }


def calculate_bertscore(reference, generated):
    from bert_score import score

    # Lightweight backbone suitable for a CPU-only laptop.
    precision, recall, f1 = score(
        [generated],
        [reference],
        model_type="distilbert-base-uncased",
        num_layers=5,
        device="cpu",
        verbose=False,
    )

    return {
        "bertscore_precision": round(
            float(precision[0]), 4
        ),
        "bertscore_recall": round(
            float(recall[0]), 4
        ),
        "bertscore_f1": round(
            float(f1[0]), 4
        ),
        "bertscore_backbone": "distilbert-base-uncased",
    }


def split_claims(summary):
    """Separate the generated summary into reviewable sentences."""

    sentences = re.split(
        r"(?<=[.!?])\s+",
        re.sub(r"\s+", " ", summary).strip(),
    )

    return [
        sentence.strip()
        for sentence in sentences
        if len(sentence.strip().split()) >= 5
    ]


def factual_consistency(summary, paper, client, output_dir):
    """
    Verify generated sentences against the original PDF.

    Important:
    - Automated predictions may be wrong.
    - Review Required is not counted as Supported.
    - Sentence-level claims may contain multiple facts.
    """

    from workspace_claim_verifier import (
        verify_claim_semantically,
    )

    claims = split_claims(summary)

    if not claims:
        return None

    records = []

    for index, claim in enumerate(claims, start=1):
        print(
            f"Checking factual claim {index}/{len(claims)}..."
        )

        try:
            verification = verify_claim_semantically(
                claim,
                paper,
                client=client,
                encoder=None,
            )

            verdict = verification.get(
                "verdict", "Review Required"
            )

            explanation = verification.get(
                "detail", ""
            )

            checks = verification.get("checks") or []

            pages = []

            for check in checks:
                source = check.get("source") or {}

                if source.get("page") is not None:
                    pages.append(str(source["page"]))

            page_numbers = ", ".join(
                sorted(set(pages))
            )

            if not explanation:
                explanation = " ".join(
                    str(check.get("explanation", ""))
                    for check in checks
                )

        except Exception as exc:
            verdict = "Review Required"
            explanation = (
                f"Verification error: "
                f"{type(exc).__name__}: {exc}"
            )
            page_numbers = ""

        records.append({
            "claim_id": index,
            "generated_claim": claim,
            "predicted_verdict": verdict,
            "pdf_pages": page_numbers,
            "explanation": explanation,
            "human_review_label": "",
        })

    counts = {
        "Supported": 0,
        "Contradicted": 0,
        "Insufficient Evidence": 0,
        "Review Required": 0,
    }

    for record in records:
        verdict = record["predicted_verdict"]

        if verdict in counts:
            counts[verdict] += 1
        else:
            counts["Review Required"] += 1

    total = len(records)

    supported_rate = (
        counts["Supported"] / total
        if total else 0.0
    )

    contradiction_rate = (
        counts["Contradicted"] / total
        if total else 0.0
    )

    csv_path = output_dir / "factual_claim_audit.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(records)

    return {
        "total_claims": total,
        "supported_claims": counts["Supported"],
        "contradicted_claims": counts["Contradicted"],
        "insufficient_evidence_claims": counts[
            "Insufficient Evidence"
        ],
        "review_required_claims": counts[
            "Review Required"
        ],
        "automated_supported_rate": round(
            supported_rate, 4
        ),
        "automated_contradiction_rate": round(
            contradiction_rate, 4
        ),
        "interpretation": (
            "Automated evidence-verifier agreement. "
            "This is not independently established "
            "factual accuracy. Manually review claims "
            "and their original PDF passages."
        ),
    }


def save_metrics_csv(metrics, output_dir):
    path = output_dir / "evaluation_metrics.csv"

    flat = {
        "model": "Qwen3-8B",
        "reference_words": metrics["reference_words"],
        "generated_words": metrics["generated_words"],
        **metrics["rouge"],
        **metrics["bertscore"],
    }

    factual = metrics.get("factual_consistency")

    if factual:
        flat["automated_supported_rate"] = factual[
            "automated_supported_rate"
        ]
        flat["total_claims"] = factual["total_claims"]
        flat["review_required_claims"] = factual[
            "review_required_claims"
        ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(flat.keys()),
        )
        writer.writeheader()
        writer.writerow(flat)

    return path


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate PaperLens Phase 3 Qwen summarization."
    )

    parser.add_argument(
        "--summary",
        required=True,
        help="Saved Phase 3 summary JSON or TXT.",
    )

    parser.add_argument(
        "--reference",
        required=True,
        help="Independent human-written reference summary TXT.",
    )

    parser.add_argument(
        "--paper",
        help="Original Phase 1 processed paper JSON.",
    )

    parser.add_argument(
        "--remote-url",
        default=os.getenv("PAPERLENS_REMOTE_URL", ""),
        help="Your Qwen Gradio HTTPS URL.",
    )

    parser.add_argument(
        "--remote-user",
        default=os.getenv("PAPERLENS_REMOTE_USER", ""),
        help="Your remote model username.",
    )

    parser.add_argument(
        "--output-dir",
        default="phase3_evaluation",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nPAPERLENS — PHASE 3 EVALUATION\n")

    reference = read_summary(args.reference)
    generated = read_summary(args.summary)

    print("Calculating ROUGE...")
    rouge = calculate_rouge(
        reference,
        generated,
    )

    print("Calculating BERTScore...")
    bertscore = calculate_bertscore(
        reference,
        generated,
    )

    factual = None

    if args.paper:
        if not args.remote_url or not args.remote_user:
            print(
                "\nFactual audit skipped: Qwen remote URL "
                "and username are not configured."
            )
        else:
            from workspace_open_models import RemoteModelClient

            password = os.getenv(
                "PAPERLENS_REMOTE_PASSWORD"
            )

            if not password:
                password = getpass.getpass(
                    "Qwen Gradio password: "
                )

            client = RemoteModelClient(
                url=args.remote_url,
                username=args.remote_user,
                password=password,
            )

            paper = read_paper(args.paper)

            print(
                "\nRunning PDF-grounded factual consistency audit..."
            )

            factual = factual_consistency(
                generated,
                paper,
                client,
                output_dir,
            )

    else:
        print(
            "\nFactual audit skipped: original Phase 1 JSON "
            "was not supplied."
        )

    results = {
        "model": "Qwen3-8B",
        "summary_file": args.summary,
        "reference_file": args.reference,
        "paper_file": args.paper,
        "reference_words": len(reference.split()),
        "generated_words": len(generated.split()),
        "rouge": rouge,
        "bertscore": bertscore,
        "factual_consistency": factual,
        "limitations": [
            "ROUGE measures lexical overlap, not factual correctness.",
            "BERTScore measures contextual similarity, not scientific truth.",
            "An independent reference summary is required.",
            "Automated factual verification can misclassify claims.",
            "A separate human review is needed for factual accuracy.",
            "Sentence-level claims may contain multiple scientific facts.",
        ],
    }

    json_path = output_dir / "evaluation_results.json"

    json_path.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    csv_path = save_metrics_csv(
        results,
        output_dir,
    )

    print("\n========== EVALUATION RESULTS ==========\n")

    print("ROUGE-1 F1 :", rouge["rouge1_f1"])
    print("ROUGE-2 F1 :", rouge["rouge2_f1"])
    print("ROUGE-L F1 :", rouge["rougeL_f1"])

    print(
        "BERTScore F1 :",
        bertscore["bertscore_f1"],
    )

    if factual:
        print(
            "Automated Supported Rate:",
            f"{factual['automated_supported_rate'] * 100:.2f}%",
        )
        print(
            "Claims checked:",
            factual["total_claims"],
        )
        print(
            "Review Required:",
            factual["review_required_claims"],
        )

    print("\nSaved results:")
    print(json_path.resolve())
    print(csv_path.resolve())

    if factual:
        print(
            (output_dir / "factual_claim_audit.csv").resolve()
        )


if __name__ == "__main__":
    main()
