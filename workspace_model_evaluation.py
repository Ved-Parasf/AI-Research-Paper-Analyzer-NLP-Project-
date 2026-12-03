"""Optional model evaluation for PaperLens Phase 2.

All scores require human-labeled reference data.
No evaluation results are invented or hardcoded.
"""

from collections import defaultdict
import csv
import hashlib
import io
import math

LABELS = ("Background", "Objective", "Method", "Result", "Other")

QUESTIONS = {
    "Research Problem":
        "What research problem or challenge does the paper address?",
    "Research Objectives and Contributions":
        "What are the authors' research objectives and contributions?",
    "Methodology and Algorithms":
        "What methodology or algorithm do the authors propose?",
    "Experimental Setup":
        "How do the authors conduct their experiments?",
    "Reported Results":
        "What results do the authors report?",
    "Limitations":
        "What limitations do the authors report?",
}


def evaluate_scibert(client, records, max_samples=250):
    """Evaluate the trained classifier on labeled test records."""
    valid = []

    for row in records:
        split = str(row.get("split") or "test").strip().lower()
        label = str(row.get("label") or "").strip()
        passage = str(row.get("text") or "").strip()

        if split == "test" and label in LABELS and passage:
            valid.append((passage, label))

    if not valid:
        raise ValueError(
            "No valid test passages found with the five SciBERT labels."
        )

    evaluated = valid[:max_samples]
    texts = [text for text, _ in evaluated]
    actual = [label for _, label in evaluated]

    predictions = client.classify(texts)

    if len(predictions) != len(actual):
        raise ValueError("SciBERT returned incomplete predictions.")

    predicted = [
        str(item.get("label") or "") for item in predictions
    ]

    if any(label not in LABELS for label in predicted):
        raise ValueError(
            "The cloud classifier returned an unknown class label."
        )

    matrix = {
        gold: {guess: 0 for guess in LABELS}
        for gold in LABELS
    }

    for gold, guess in zip(actual, predicted):
        matrix[gold][guess] += 1

    per_class = []

    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(
            matrix[other][label]
            for other in LABELS if other != label
        )
        fn = sum(
            matrix[label][other]
            for other in LABELS if other != label
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class.append({
            "Class": label,
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1": round(f1, 4),
            "Support": sum(matrix[label].values()),
        })

    n = len(actual)

    return {
        "samples": n,
        "accuracy": sum(
            a == b for a, b in zip(actual, predicted)
        ) / n,
        "macro_precision": sum(
            row["Precision"] for row in per_class
        ) / len(LABELS),
        "macro_recall": sum(
            row["Recall"] for row in per_class
        ) / len(LABELS),
        "macro_f1": sum(
            row["F1"] for row in per_class
        ) / len(LABELS),
        "per_class": per_class,
        "confusion": [
            {"Actual class": label, **matrix[label]}
            for label in LABELS
        ],
        "evaluation_note": (
            "Evaluated on held-out labeled test passages. "
            "Scores describe rhetorical-role classification, "
            "not factual correctness of extracted scientific claims."
        ),
    }


def make_bge_template(extraction):
    """Create an unlabeled candidate-pool relevance template."""
    fields = extraction.get("fields") or {}
    unique = {}

    for field, passages in fields.items():
        for item in passages or []:
            if not isinstance(item, dict):
                continue

            passage = str(
                item.get("text") or item.get("context") or ""
            ).strip()

            if not passage:
                continue

            page = item.get("page_number") or 0
            identity = f"{page}|{passage}"
            uid = hashlib.sha256(
                identity.encode("utf-8")
            ).hexdigest()[:12]

            row = unique.setdefault(uid, {
                "passage_id": uid,
                "page_number": page,
                "passage": passage,
                "fields": set(),
            })
            row["fields"].add(field)

    pool = list(unique.values())
    result = []

    for field, question in QUESTIONS.items():
        preferred = [
            item for item in pool
            if field in item["fields"]
        ][:6]

        others = [
            item for item in pool
            if field not in item["fields"]
        ]

        selected = preferred + others[:max(0, 14 - len(preferred))]

        for item in selected:
            result.append({
                "field": field,
                "question": question,
                "passage_id": item["passage_id"],
                "page_number": item["page_number"],
                "passage": item["passage"],
                "relevant": "",
            })

    return result


def _cosine(a, b):
    dot = sum(float(x) * float(y) for x, y in zip(a, b))
    norm_a = math.sqrt(sum(float(x) ** 2 for x in a))
    norm_b = math.sqrt(sum(float(x) ** 2 for x in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def _ranking_metrics(order, labels):
    k = 5
    first_five = order[:k]

    hits = sum(labels[i] for i in first_five)
    positives = sum(labels)

    first_rank = next(
        (i + 1 for i, index in enumerate(order) if labels[index]),
        None,
    )

    dcg = sum(
        labels[index] / math.log2(position + 2)
        for position, index in enumerate(first_five)
    )

    ideal = sum(
        1 / math.log2(position + 2)
        for position in range(min(k, positives))
    )

    return {
        "Precision@5": hits / k,
        "Recall@5": hits / positives if positives else 0.0,
        "MRR": 1 / first_rank if first_rank else 0.0,
        "nDCG@5": dcg / ideal if ideal else 0.0,
    }


def evaluate_bge(client, records, use_scibert=False):
    """Measure ranking within fully judged candidate pools.

    This is NOT a claim of full-document recall unless the entire
    document passage collection has been judged.
    """
    from workspace_scibert import ROLE_HINTS

    groups = defaultdict(list)

    for row in records:
        question = str(row.get("question") or "").strip()
        field = str(row.get("field") or "").strip()
        passage = str(row.get("passage") or "").strip()
        judgment = str(row.get("relevant") or "").strip()

        if not question or not field or not passage:
            continue

        if judgment not in ("0", "1"):
            raise ValueError(
                "Every relevance label must be 0 or 1. "
                "Fill the downloaded template manually first."
            )

        groups[(field, question)].append(
            (passage, int(judgment))
        )

    if not groups:
        raise ValueError("No labeled retrieval questions found.")

    rows = []

    for (field, question), entries in groups.items():
        texts = [text for text, _ in entries]
        labels = [label for _, label in entries]

        if len(entries) < 6 or not any(labels) or all(labels):
            raise ValueError(
                f"{field}: use at least six judged passages, "
                "including relevant and non-relevant examples."
            )

        vectors = client.embed([question] + texts)

        scores = [
            _cosine(vectors[0], vector)
            for vector in vectors[1:]
        ]

        base_order = sorted(
            range(len(texts)),
            key=lambda i: -scores[i],
        )

        bge = _ranking_metrics(base_order, labels)

        row = {
            "Field": field,
            "BGE Precision@5": bge["Precision@5"],
            "BGE Recall@5": bge["Recall@5"],
            "BGE MRR": bge["MRR"],
            "BGE nDCG@5": bge["nDCG@5"],
        }

        if use_scibert:
            predictions = client.classify(texts)
            allowed = ROLE_HINTS.get(field, set())

            def support(index):
                prediction = predictions[index]
                confidence = float(
                    prediction.get("confidence") or 0.0
                )

                if (
                    prediction.get("label") in allowed
                    and confidence >= 0.75
                ):
                    return confidence
                return 0.0

            # Same conservative selection policy as Phase 2:
            # preserve BGE top two, rerank the remaining candidates.
            combined_order = (
                base_order[:2]
                + sorted(base_order[2:], key=lambda i: -support(i))
            )

            combined = _ranking_metrics(
                combined_order, labels
            )

            row.update({
                "Combined Precision@5":
                    combined["Precision@5"],
                "Combined Recall@5":
                    combined["Recall@5"],
                "Combined MRR":
                    combined["MRR"],
                "Combined nDCG@5":
                    combined["nDCG@5"],
            })

        rows.append(row)

    metrics = [
        key for key in rows[0]
        if key != "Field"
    ]

    averages = {
        metric: sum(row[metric] for row in rows) / len(rows)
        for metric in metrics
    }

    return {
        "evaluated_questions": len(rows),
        "averages": averages,
        "per_question": rows,
        "scope": (
            "Metrics are calculated within the manually judged "
            "candidate passages only. They are not full-PDF "
            "retrieval recall unless all document passages "
            "have been included and judged."
        ),
    }


def _csv_bytes(rows):
    if not rows:
        return b""

    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer, fieldnames=list(rows[0].keys())
    )
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8-sig")


def render_model_evaluation(extraction, client_factory):
    """Optional, collapsed evaluation area inside Phase 2."""
    import streamlit as st
    import json

    with st.expander(
        "Model Evaluation — SciBERT and BGE",
        expanded=False,
    ):
        st.caption(
            "This evaluates PaperLens models, not the evaluation "
            "metrics mentioned inside the uploaded research paper. "
            "No training or fine-tuning is performed here."
        )

        scibert_tab = st.container()

        with scibert_tab:
            st.markdown(
                "**Held-out SciBERT classification evaluation**"
            )

            st.caption(
                "Upload the official CSAbstruct test CSV, or the "
                "combined labeled CSV containing a split=test column."
            )

            uploaded = st.file_uploader(
                "CSAbstruct labeled test CSV",
                type=["csv"],
                key="paperlens_scibert_test_csv",
            )

            sample_limit = st.number_input(
                "Maximum test passages to evaluate",
                min_value=50,
                max_value=10000,
                value=250,
                step=50,
                key="paperlens_scibert_eval_limit",
            )

            if st.button(
                "Evaluate trained SciBERT",
                key="paperlens_run_scibert_eval",
            ):
                try:
                    if uploaded is None:
                        raise ValueError(
                            "Upload the labeled test CSV first."
                        )

                    text = uploaded.getvalue().decode(
                        "utf-8-sig"
                    )
                    rows = list(csv.DictReader(
                        io.StringIO(text)
                    ))

                    if not rows:
                        raise ValueError(
                            "The uploaded CSV is empty."
                        )

                    if "split" not in rows[0]:
                        if not uploaded.name.lower().startswith(
                            "csabstruct_test"
                        ):
                            raise ValueError(
                                "A CSV without a split column "
                                "must be the official csabstruct_test CSV."
                            )

                    

                    client = client_factory()
                    status = client.status()

                    if not status.get("scibert_ready"):
                        raise ValueError(
                            "Fine-tuned SciBERT is not loaded "
                            "on the connected cloud server."
                        )

                    with st.spinner(
                        "Classifying held-out test passages..."
                    ):
                        report = evaluate_scibert(
                            client, rows, int(sample_limit)
                        )

                    st.session_state[
                        "paperlens_scibert_eval_report"
                    ] = report

                except Exception as exc:
                    st.error(
                        "SciBERT evaluation unavailable: "
                        + str(exc)
                    )

            report = st.session_state.get(
                "paperlens_scibert_eval_report"
            )

            if report:
                a, b, c, d = st.columns(4)
                a.metric(
                    "Accuracy",
                    f"{report['accuracy']:.2%}",
                )
                b.metric(
                    "Macro Precision",
                    f"{report['macro_precision']:.2%}",
                )
                c.metric(
                    "Macro Recall",
                    f"{report['macro_recall']:.2%}",
                )
                d.metric(
                    "Macro F1",
                    f"{report['macro_f1']:.2%}",
                )

                st.caption(
                    f"Evaluated passages: {report['samples']}"
                )

                st.markdown("**Per-class evaluation**")
                st.dataframe(
                    report["per_class"],
                    use_container_width=True,
                    hide_index=True,
                )

                st.markdown("**Confusion matrix**")
                st.dataframe(
                    report["confusion"],
                    use_container_width=True,
                    hide_index=True,
                )

                st.download_button(
                    "Download SciBERT evaluation JSON",
                    json.dumps(report, indent=2),
                    file_name="scibert_evaluation.json",
                    mime="application/json",
                    key="paperlens_export_scibert_eval",
                )

        if False:  # Hide BGE evaluation section:
            scibert_tab = st.container()

            st.caption(
                "Step 1: Download the relevance-labeling template. "
                "Step 2: For each question, mark every candidate "
                "passage relevant=1 or relevant=0. "
                "Step 3: Upload the completed CSV to evaluate ranking."
            )

            template = make_bge_template(extraction)

            if template:
                st.download_button(
                    "Download BGE relevance-labeling template",
                    _csv_bytes(template),
                    file_name="paperlens_bge_gold_template.csv",
                    mime="text/csv",
                    key="paperlens_export_bge_template",
                )
            else:
                st.info(
                    "Generate Phase 2 information first "
                    "to prepare candidate passages."
                )

            uploaded_gold = st.file_uploader(
                "Completed BGE relevance labels (CSV)",
                type=["csv"],
                key="paperlens_bge_gold_csv",
            )

            if st.button(
                "Evaluate BGE and SciBERT-assisted ranking",
                key="paperlens_run_bge_eval",
            ):
                try:
                    if uploaded_gold is None:
                        raise ValueError(
                            "Upload a completed relevance CSV first."
                        )

                    records = list(csv.DictReader(
                        io.StringIO(
                            uploaded_gold.getvalue().decode(
                                "utf-8-sig"
                            )
                        )
                    ))


                    client = client_factory()
                    status = client.status()

                    if not status.get("bge_ready"):
                        raise ValueError(
                            "BGE is not ready on the cloud server."
                        )

                    with st.spinner(
                        "Ranking manually labeled passages..."
                    ):
                        result = evaluate_bge(
                            client,
                            records,
                            use_scibert=bool(
                                status.get("scibert_ready")
                            ),
                        )

                    st.session_state[
                        "paperlens_bge_eval_report"
                    ] = result

                except Exception as exc:
                    st.error(
                        "Retrieval evaluation unavailable: "
                        + str(exc)
                    )

            result = st.session_state.get(
                "paperlens_bge_eval_report"
            )

            if result:
                st.caption(
                    f"Evaluated questions: "
                    f"{result['evaluated_questions']}"
                )

                st.markdown("**Average retrieval scores**")
                st.dataframe(
                    [{
                        "Metric": name,
                        "Score": round(value, 4),
                    } for name, value
                      in result["averages"].items()],
                    use_container_width=True,
                    hide_index=True,
                )

                st.markdown("**Per-question comparison**")
                st.dataframe(
                    result["per_question"],
                    use_container_width=True,
                    hide_index=True,
                )

                st.warning(result["scope"])

                st.download_button(
                    "Download BGE evaluation JSON",
                    json.dumps(result, indent=2),
                    file_name="bge_scibert_retrieval_evaluation.json",
                    mime="application/json",
                    key="paperlens_export_bge_eval",
                )
