
"""PaperLens Phase 3 unified evaluation dashboard.

ROUGE/BERTScore: generated overview vs original author abstract.
Factual consistency: generated overview vs original PDF evidence.

Existing custom-reference evaluations are preserved on disk.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import streamlit as st


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _read_csv(path):
    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))
    except (OSError, ValueError):
        return []


def _summary_text(summary):
    return str(
        (summary.get("paper_overview") or {}).get("summary")
        or summary.get("full_summary")
        or ""
    ).strip()


def _summary_hash(summary_path):
    return hashlib.sha256(
        Path(summary_path).read_bytes()
    ).hexdigest()


def _extract_author_abstract(paper):
    """Identify the author's abstract in original Phase 1 text."""
    pages = paper.get("pages") or []

    for index, page in enumerate(pages[:3]):
        text = str(page.get("cleaned_text") or "")
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        for i, line in enumerate(lines):
            match = re.match(
                r"^Abstract\b[\s.:\-—–]*(.*)$",
                line,
                flags=re.IGNORECASE,
            )
            if not match:
                continue

            collected = [match.group(1)] if match.group(1) else []

            following = lines[i + 1:]

            # Include the next page when the abstract crosses pages.
            if index + 1 < len(pages):
                following += [
                    x.strip()
                    for x in str(
                        pages[index + 1].get("cleaned_text") or ""
                    ).splitlines()
                    if x.strip()
                ]

            for next_line in following:
                if re.match(
                    r"^(?:(?:\d+|[IVX]+)\s*[.)]?\s*)?"
                    r"(?:Introduction|Keywords|Index Terms)\b",
                    next_line,
                    flags=re.IGNORECASE,
                ):
                    break

                collected.append(next_line)

                if len(" ".join(collected).split()) >= 450:
                    break

            abstract = " ".join(collected).strip()

            abstract = re.split(
                r"\b(?:1\s*\.?\s+Introduction|"
                r"Keywords|Index Terms)\b",
                abstract,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip()

            if 45 <= len(abstract.split()) <= 500:
                return abstract

    return None


def _numeric_fields(value, prefix=""):
    """Flatten metric reports without assuming one JSON schema."""
    fields = {}

    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            fields.update(_numeric_fields(child, path))

    elif isinstance(value, list):
        for i, child in enumerate(value[:50]):
            fields.update(_numeric_fields(child, f"{prefix}.{i}"))

    elif isinstance(value, (int, float, str)) and not isinstance(value, bool):
        try:
            number = float(value)
            if math.isfinite(number):
                fields[prefix] = number
        except (TypeError, ValueError):
            pass

    return fields


def _metrics_from_report(folder):
    """Read ROUGE and BERTScore from the existing evaluator outputs."""
    report = _read_json(folder / "evaluation_results.json")
    flat = _numeric_fields(report)

    rows = _read_csv(folder / "evaluation_metrics.csv")

    for row in rows:
        if "metric" in row and "value" in row:
            flat[str(row["metric"])] = row["value"]
        else:
            flat.update(row)

    numeric = _numeric_fields(flat)

    def find_score(token):
        candidates = []

        for key, value in numeric.items():
            normalized = re.sub(r"[^a-z0-9]", "", key.lower())
            if token not in normalized:
                continue

            if "precision" in normalized or "recall" in normalized:
                continue

            is_f1 = any(
                x in normalized
                for x in ("f1", "fmeasure", "fscore")
            )

            exact = normalized.endswith(token)

            if is_f1 or exact:
                priority = 0 if is_f1 else 1
                candidates.append((priority, value))

        candidates.sort(key=lambda item: item[0])
        return candidates[0][1] if candidates else None

    return {
        "rouge1": find_score("rouge1"),
        "rouge2": find_score("rouge2"),
        "rougel": find_score("rougel"),
        "bertscore": find_score("bertscore"),
    }


def _abstract_folder(root, summary_path):
    return (
        Path(root)
        / "data"
        / "phase3_abstract_evaluations"
        / Path(summary_path).stem
    )


def _abstract_cache_valid(folder, summary_path, abstract):
    metadata = _read_json(folder / "abstract_evaluation_metadata.json")

    expected = hashlib.sha256(
        Path(summary_path).read_bytes()
        + abstract.encode("utf-8")
    ).hexdigest()

    return (
        metadata.get("source_hash") == expected
        and (folder / "evaluation_results.json").exists()
    )


def _evaluation_python(root):
    for candidate in (
        root / ".venv_eval" / "Scripts" / "python.exe",
        root / ".venv_eval" / "bin" / "python",
    ):
        if candidate.is_file():
            return candidate
    return None


def _run_abstract_metrics(root, summary_path, abstract, folder):
    evaluator = root / "evaluate_qwen_phase3.py"
    python_exe = _evaluation_python(root)

    if not evaluator.is_file():
        raise FileNotFoundError(
            "evaluate_qwen_phase3.py was not found in the project root."
        )

    if python_exe is None:
        raise FileNotFoundError(
            "The .venv_eval evaluation environment was not found."
        )

    folder.mkdir(parents=True, exist_ok=True)

    reference = folder / "author_abstract.txt"
    reference.write_text(abstract, encoding="utf-8")

    command = [
        str(python_exe),
        str(evaluator),
        "--summary", str(summary_path),
        "--reference", str(reference),
        "--output-dir", str(folder),
    ]

    result = subprocess.run(
        command,
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=900,
    )

    if result.returncode != 0:
        raise RuntimeError(
            (result.stderr or result.stdout or "Evaluator failed.")[-3000:]
        )

    scores = _metrics_from_report(folder)

    if not any(value is not None for value in scores.values()):
        raise RuntimeError(
            "The evaluator finished but no ROUGE/BERTScore values "
            "could be read from its report."
        )

    source_hash = hashlib.sha256(
        summary_path.read_bytes() + abstract.encode("utf-8")
    ).hexdigest()

    (folder / "abstract_evaluation_metadata.json").write_text(
        json.dumps(
            {
                "source_hash": source_hash,
                "reference_type": "original_author_abstract",
                "summary_file": summary_path.name,
                "abstract_word_count": len(abstract.split()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _factual_folder(root, summary_path):
    return (
        Path(root)
        / "data"
        / "phase3_pdf_factual_evaluations"
        / Path(summary_path).stem
    )


def _find_factual_report(root, summary_path):
    """Load current audit or a matching historical audit."""
    folder = _factual_folder(root, summary_path)
    saved = _read_json(folder / "factual_results.json")

    if saved.get("summary_hash") == _summary_hash(summary_path):
        return saved.get("result") or {}, folder, "Current PDF evaluation"

    for report_path in sorted(
        Path(root).glob("phase3_evaluation*/evaluation_results.json"),
        reverse=True,
    ):
        report = _read_json(report_path)
        recorded = str(report.get("summary_file") or "")

        # Never reuse another paper's factual audit.
        if not recorded or Path(recorded).name != summary_path.name:
            continue

        if not any(
            key in report
            for key in (
                "factual_consistency",
                "factual_audit",
                "factual_metrics",
            )
        ):
            continue

        return report, report_path.parent, "Previous PDF evaluation"

    return {}, None, None


def _factual_counts(report, folder):
    rows = _read_csv(folder / "factual_claim_audit.csv") if folder else []

    verdicts = []

    for row in rows:
        normalized = {
            str(key).lower().strip(): value
            for key, value in row.items()
        }

        verdict = next(
            (
                normalized[key]
                for key in (
                    "verdict",
                    "status",
                    "classification",
                    "factual_status",
                    "decision",
                    "label",
                )
                if normalized.get(key)
            ),
            "",
        )

        if verdict:
            verdicts.append(str(verdict).strip().lower())

    if verdicts:
        supported = sum(v == "supported" for v in verdicts)
        contradicted = sum(v == "contradicted" for v in verdicts)
        insufficient = sum(
            "insufficient" in v for v in verdicts
        )
        review = sum("review" in v for v in verdicts)

        return {
            "total": len(verdicts),
            "supported": supported,
            "contradicted": contradicted,
            "insufficient": insufficient,
            "review": review,
            "rows": rows,
        }

    candidates = [report]

    if isinstance(report, dict):
        for key in (
            "factual_consistency",
            "factual_audit",
            "factual_metrics",
            "result",
            "summary",
        ):
            value = report.get(key)
            if isinstance(value, dict):
                candidates.append(value)

    for item in candidates:
        if not isinstance(item, dict):
            continue

        def number(*keys):
            for key in keys:
                value = item.get(key)
                if isinstance(value, (int, float)):
                    return int(value)
            return None

        total = number("claims_checked", "total_claims", "total")
        supported = number("supported", "supported_claims")

        if total is not None and supported is not None:
            return {
                "total": total,
                "supported": supported,
                "contradicted": number("contradicted") or 0,
                "insufficient": number("insufficient_evidence") or 0,
                "review": number("review_required") or 0,
                "rows": rows,
            }

    return None


def _run_factual_audit(root, summary_path, summary, paper, qwen_factory):
    from evaluate_qwen_phase3 import factual_consistency

    client = qwen_factory()

    if not client.status().get("generation_ready"):
        raise RuntimeError(
            "Qwen is not ready. Check your cloud notebook connection."
        )

    folder = _factual_folder(root, summary_path)
    folder.mkdir(parents=True, exist_ok=True)

    generated_text = _summary_text(summary)

    if not generated_text:
        raise ValueError("The generated summary is empty.")

    result = factual_consistency(
        generated_text,
        paper,
        client,
        folder,
    )

    (folder / "factual_results.json").write_text(
        json.dumps(
            {
                "summary_hash": _summary_hash(summary_path),
                "reference_type": "original_pdf_evidence",
                "summary_file": summary_path.name,
                "result": result,
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )


def render_phase3_evaluation(
    root,
    summary_path,
    summary,
    paper,
    qwen_factory,
):
    """Show each evaluation result below its own button."""
    root = Path(root)
    summary_path = Path(summary_path)

    abstract = _extract_author_abstract(paper)
    abstract_folder = _abstract_folder(root, summary_path)

    # Visibility state is unique for each generated summary.
    abstract_key = f"show_abstract_{summary_path.stem}"
    factual_key = f"show_factual_{summary_path.stem}"

    st.divider()

    with st.expander("Run or Update Evaluation", expanded=True):

        # =====================================
        # 1. ABSTRACT-BASED ROUGE AND BERTSCORE
        # =====================================

        st.markdown("### ROUGE and BERTScore")

        st.caption(
            "Reference: Original author's abstract "
            "extracted from the selected research paper PDF."
        )

        if abstract:
            with st.expander("View original author abstract"):
                st.write(abstract)

            cached_abstract = _abstract_cache_valid(
                abstract_folder,
                summary_path,
                abstract,
            )

            button_label = (
                "Show Abstract-Based ROUGE + BERTScore"
                if cached_abstract
                else "Calculate Abstract-Based ROUGE + BERTScore"
            )

            if st.button(
                button_label,
                key=f"calculate_abstract_{summary_path.stem}",
                use_container_width=True,
                type="primary",
            ):
                if not cached_abstract:
                    with st.spinner(
                        "Calculating ROUGE and BERTScore..."
                    ):
                        try:
                            _run_abstract_metrics(
                                root,
                                summary_path,
                                abstract,
                                abstract_folder,
                            )
                        except Exception as exc:
                            st.error(str(exc))
                        else:
                            st.session_state[abstract_key] = True
                            st.rerun()
                else:
                    st.session_state[abstract_key] = True
                    st.rerun()

            # DISPLAY RESULTS BELOW ABSTRACT BUTTON
            if st.session_state.get(abstract_key, False):

                if _abstract_cache_valid(
                    abstract_folder,
                    summary_path,
                    abstract,
                ):
                    scores = _metrics_from_report(
                        abstract_folder
                    )

                    st.markdown("#### Abstract Evaluation Results")

                    cols = st.columns(4)

                    metrics = [
                        ("ROUGE-1 F1", "rouge1"),
                        ("ROUGE-2 F1", "rouge2"),
                        ("ROUGE-L F1", "rougel"),
                        ("BERTScore F1", "bertscore"),
                    ]

                    for col, (label, key) in zip(cols, metrics):
                        value = scores.get(key)

                        with col:
                            st.metric(
                                label,
                                f"{value:.4f}"
                                if value is not None
                                else "—",
                            )

                    st.caption(
                        "These scores measure similarity "
                        "to the author's abstract, not "
                        "complete full-paper summary quality."
                    )

                    metrics_csv = (
                        abstract_folder / "evaluation_metrics.csv"
                    )

                    if metrics_csv.exists():
                        st.download_button(
                            "Download Abstract Metrics CSV",
                            metrics_csv.read_bytes(),
                            file_name="abstract_evaluation_metrics.csv",
                            mime="text/csv",
                            key=f"abstract_csv_{summary_path.stem}",
                        )

        else:
            st.warning(
                "The original abstract could not be "
                "identified reliably in Phase 1 text."
            )

        st.divider()

        # =====================================
        # 2. PDF-BASED FACTUAL CONSISTENCY
        # =====================================

        st.markdown("### Factual Consistency")

        st.caption(
            "Checks generated claims against the "
            "original PDF using your Qwen-powered verifier."
        )

        factual_report, factual_dir, provenance = (
            _find_factual_report(root, summary_path)
        )

        counts = _factual_counts(
            factual_report,
            factual_dir,
        )

        factual_button_label = (
            "Show Saved Factual Consistency Results"
            if counts
            else "Run Factual Consistency Evaluation"
        )

        if st.button(
            factual_button_label,
            key=f"run_factual_{summary_path.stem}",
            use_container_width=True,
        ):
            if counts:
                st.session_state[factual_key] = True
                st.rerun()
            else:
                with st.spinner(
                    "Checking claims against original PDF..."
                ):
                    try:
                        _run_factual_audit(
                            root,
                            summary_path,
                            summary,
                            paper,
                            qwen_factory,
                        )
                    except Exception as exc:
                        st.error(str(exc))
                    else:
                        st.session_state[factual_key] = True
                        st.rerun()

        # DISPLAY RESULTS BELOW FACTUAL BUTTON
        if st.session_state.get(factual_key, False):

            factual_report, factual_dir, provenance = (
                _find_factual_report(root, summary_path)
            )

            counts = _factual_counts(
                factual_report,
                factual_dir,
            )

            if counts and counts["total"]:

                st.markdown("#### Factual Consistency Results")

                a, b, c = st.columns(3)

                with a:
                    st.metric(
                        "Claims checked",
                        counts["total"],
                    )

                with b:
                    st.metric(
                        "Supported",
                        counts["supported"],
                    )

                with c:
                    rate = (
                        100
                        * counts["supported"]
                        / counts["total"]
                    )

                    st.metric(
                        "Automated support rate",
                        f"{rate:.1f}%",
                    )

                st.progress(
                    counts["supported"] / counts["total"]
                )

                st.caption(
                    f"Contradicted: {counts['contradicted']} | "
                    f"Insufficient Evidence: {counts['insufficient']} | "
                    f"Review Required: {counts['review']}"
                )

                if provenance:
                    st.caption(provenance)

                if counts.get("rows"):
                    with st.expander(
                        "View factual claim verification"
                    ):
                        st.dataframe(
                            counts["rows"],
                            hide_index=True,
                            use_container_width=True,
                        )

                        if factual_dir:
                            audit_csv = (
                                factual_dir
                                / "factual_claim_audit.csv"
                            )

                            if audit_csv.exists():
                                st.download_button(
                                    "Download Factual Claim Audit CSV",
                                    audit_csv.read_bytes(),
                                    file_name="factual_claim_audit.csv",
                                    mime="text/csv",
                                    key=(
                                        f"factual_csv_details_"
                                        f"{summary_path.stem}"
                                    ),
                                )

                st.caption(
                    "Automated support is not proof "
                    "of complete factual accuracy."
                )

            else:
                st.info(
                    "No readable factual consistency "
                    "results are available yet."
                )

    
