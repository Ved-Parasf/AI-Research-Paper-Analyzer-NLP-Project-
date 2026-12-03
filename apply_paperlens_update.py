
"""PaperLens Phase 2 — SciBERT and BGE Model Evaluation.

Evaluates the existing trained SciBERT classifier and BGE retrieval.

SciBERT:
    Accuracy, Macro Precision, Macro Recall, Macro F1,
    per-class metrics, confusion matrix.

BGE:
    Precision@5, Recall@5, MRR, nDCG@5.
    Optional comparison with SciBERT-assisted reranking.

This module never trains models, modifies Phase 1 data,
or replaces the existing Phase 2 scientific information.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math

from collections import defaultdict


LABELS = (
    "Background",
    "Objective",
    "Method",
    "Result",
    "Other",
)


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


# ============================================================
# 1. SCIBERT CLASSIFICATION EVALUATION
# ============================================================

def evaluate_scibert(
    client,
    records,
    max_samples=250,
):
    """Evaluate SciBERT using held-out labeled test passages."""

    valid = []

    for row in records:

        split = str(
            row.get("split") or "test"
        ).strip().lower()

        label = str(
            row.get("label") or ""
        ).strip()

        passage = str(
            row.get("text") or ""
        ).strip()

        if (
            split == "test"
            and label in LABELS
            and passage
        ):
            valid.append((passage, label))

    if not valid:
        raise ValueError(
            "No valid test passages found. "
            "Upload the official CSAbstruct test dataset."
        )

    evaluated = valid[:int(max_samples)]

    texts = [
        text for text, _ in evaluated
    ]

    actual = [
        label for _, label in evaluated
    ]

    predictions = client.classify(texts)

    if len(predictions) != len(actual):
        raise ValueError(
            "SciBERT returned incomplete predictions."
        )

    predicted = [
        str(item.get("label") or "")
        for item in predictions
    ]

    if any(label not in LABELS for label in predicted):
        raise ValueError(
            "SciBERT returned an unknown classification label."
        )

    # Rows represent actual labels.
    # Columns represent predicted labels.

    matrix = {
        actual_label: {
            predicted_label: 0
            for predicted_label in LABELS
        }
        for actual_label in LABELS
    }

    for gold, guess in zip(actual, predicted):
        matrix[gold][guess] += 1

    per_class = []

    raw_precisions = []
    raw_recalls = []
    raw_f1_scores = []

    for label in LABELS:

        tp = matrix[label][label]

        fp = sum(
            matrix[other][label]
            for other in LABELS
            if other != label
        )

        fn = sum(
            matrix[label][other]
            for other in LABELS
            if other != label
        )

        precision = (
            tp / (tp + fp)
            if (tp + fp) else 0.0
        )

        recall = (
            tp / (tp + fn)
            if (tp + fn) else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) else 0.0
        )

        raw_precisions.append(precision)
        raw_recalls.append(recall)
        raw_f1_scores.append(f1)

        per_class.append({
            "Class": label,
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1": round(f1, 4),
            "Support": sum(matrix[label].values()),
        })

    total = len(actual)

    accuracy = (
        sum(
            gold == guess
            for gold, guess in zip(actual, predicted)
        ) / total
    )

    return {
        "samples": total,

        "accuracy": accuracy,

        "macro_precision":
            sum(raw_precisions) / len(LABELS),

        "macro_recall":
            sum(raw_recalls) / len(LABELS),

        "macro_f1":
            sum(raw_f1_scores) / len(LABELS),

        "per_class": per_class,

        "confusion": [
            {
                "Actual class": label,
                **matrix[label],
            }
            for label in LABELS
        ],

        "evaluation_note": (
            "Results describe SciBERT's five-class "
            "rhetorical-role classification on held-out "
            "labeled passages. They do not prove the "
            "scientific accuracy of generated explanations."
        ),
    }


# ============================================================
# 2. BGE EVALUATION DATASET TEMPLATE
# ============================================================

def make_bge_template(extraction):
    """Prepare candidate passages for manual relevance labeling."""

    fields = extraction.get("fields") or {}

    unique = {}

    for field, passages in fields.items():

        for item in passages or []:

            if not isinstance(item, dict):
                continue

            passage = str(
                item.get("text")
                or item.get("context")
                or ""
            ).strip()

            if not passage:
                continue

            page = item.get("page_number") or 0

            identity = f"{page}|{passage}"

            passage_id = hashlib.sha256(
                identity.encode("utf-8")
            ).hexdigest()[:12]

            record = unique.setdefault(
                passage_id,
                {
                    "passage_id": passage_id,
                    "page_number": page,
                    "passage": passage,
                    "fields": set(),
                }
            )

            record["fields"].add(field)

    pool = list(unique.values())

    template = []

    for field, question in QUESTIONS.items():

        preferred = [
            item for item in pool
            if field in item["fields"]
        ][:6]

        others = [
            item for item in pool
            if field not in item["fields"]
        ]

        selected = (
            preferred
            + others[:max(0, 14 - len(preferred))]
        )

        for item in selected:

            template.append({
                "field": field,
                "question": question,
                "passage_id": item["passage_id"],
                "page_number": item["page_number"],
                "passage": item["passage"],
                "relevant": "",
            })

    return template


# ============================================================
# 3. RETRIEVAL METRICS
# ============================================================

def _cosine(a, b):
    """Calculate cosine similarity between two embeddings."""

    if len(a) != len(b):
        raise ValueError(
            "BGE returned incompatible embedding dimensions."
        )

    dot = sum(
        float(x) * float(y)
        for x, y in zip(a, b)
    )

    norm_a = math.sqrt(
        sum(float(x) ** 2 for x in a)
    )

    norm_b = math.sqrt(
        sum(float(y) ** 2 for y in b)
    )

    if not norm_a or not norm_b:
        return 0.0

    return dot / (norm_a * norm_b)


def _ranking_metrics(order, labels):
    """Calculate retrieval metrics at rank five."""

    k = 5

    top_five = order[:k]

    hits = sum(
        labels[index]
        for index in top_five
    )

    total_relevant = sum(labels)

    first_relevant_rank = next(
        (
            position + 1
            for position, index in enumerate(order)
            if labels[index]
        ),
        None,
    )

    dcg = sum(
        labels[index] / math.log2(position + 2)
        for position, index in enumerate(top_five)
    )

    ideal_dcg = sum(
        1 / math.log2(position + 2)
        for position in range(
            min(k, total_relevant)
        )
    )

    return {
        "Precision@5":
            hits / k,

        "Recall@5":
            hits / total_relevant
            if total_relevant else 0.0,

        "MRR":
            1 / first_relevant_rank
            if first_relevant_rank else 0.0,

        "nDCG@5":
            dcg / ideal_dcg
            if ideal_dcg else 0.0,
    }


# ============================================================
# 4. BGE + SCIBERT COMPARATIVE EVALUATION
# ============================================================

def evaluate_bge(
    client,
    records,
    use_scibert=False,
):
    """Compare BGE against SciBERT-assisted evidence ranking.

    All records in a question's candidate pool must have
    manual relevance labels of 0 or 1.

    These are candidate-pool retrieval metrics. They do not
    establish full-document recall unless the complete
    document passage set was judged.
    """

    from workspace_scibert import ROLE_HINTS

    groups = defaultdict(list)

    for row in records:

        question = str(
            row.get("question") or ""
        ).strip()

        field = str(
            row.get("field") or ""
        ).strip()

        passage = str(
            row.get("passage") or ""
        ).strip()

        judgment = str(
            row.get("relevant") or ""
        ).strip()

        if not question or not field or not passage:
            continue

        if judgment not in ("0", "1"):
            raise ValueError(
                "Each passage must be manually labeled "
                "relevant=1 or relevant=0."
            )

        groups[(field, question)].append(
            (passage, int(judgment))
        )

    if not groups:
        raise ValueError(
            "No labeled retrieval questions were found."
        )

    results = []

    for (field, question), entries in groups.items():

        texts = [
            text for text, _ in entries
        ]

        labels = [
            label for _, label in entries
        ]

        if (
            len(entries) < 6
            or not any(labels)
            or all(labels)
        ):
            raise ValueError(
                f"{field}: provide at least six manually "
                "judged passages containing both relevant "
                "and non-relevant examples."
            )

        # Use the existing cloud BGE model.
        vectors = client.embed(
            [question] + texts
        )

        if len(vectors) != len(texts) + 1:
            raise ValueError(
                "BGE returned incomplete embeddings."
            )

        similarities = [
            _cosine(vectors[0], vector)
            for vector in vectors[1:]
        ]

        base_order = sorted(
            range(len(texts)),
            key=lambda index: -similarities[index],
        )

        bge_metrics = _ranking_metrics(
            base_order,
            labels,
        )

        row = {
            "Field": field,

            "BGE Precision@5":
                bge_metrics["Precision@5"],

            "BGE Recall@5":
                bge_metrics["Recall@5"],

            "BGE MRR":
                bge_metrics["MRR"],

            "BGE nDCG@5":
                bge_metrics["nDCG@5"],
        }

        if use_scibert:

            predictions = client.classify(texts)

            if len(predictions) != len(texts):
                raise ValueError(
                    "SciBERT returned incomplete predictions."
                )

            allowed_roles = ROLE_HINTS.get(
                field, set()
            )

            def support(index):

                prediction = predictions[index]

                label = prediction.get("label")

                confidence = float(
                    prediction.get("confidence") or 0.0
                )

                if (
                    label in allowed_roles
                    and confidence >= 0.75
                ):
                    return confidence

                return 0.0

            # Same conservative policy used by Phase 2.
            # Preserve BGE's top two results.
            # Rerank only the remaining candidates.

            combined_order = (
                base_order[:2]
                + sorted(
                    base_order[2:],
                    key=lambda index: -support(index),
                )
            )

            combined_metrics = _ranking_metrics(
                combined_order,
                labels,
            )

            row.update({
                "Combined Precision@5":
                    combined_metrics["Precision@5"],

                "Combined Recall@5":
                    combined_metrics["Recall@5"],

                "Combined MRR":
                    combined_metrics["MRR"],

                "Combined nDCG@5":
                    combined_metrics["nDCG@5"],
            })

        results.append(row)

    metric_names = [
        key for key in results[0]
        if key != "Field"
    ]

    averages = {
        metric: (
            sum(row[metric] for row in results)
            / len(results)
        )
        for metric in metric_names
    }

    return {
        "evaluated_questions": len(results),

        "averages": averages,

        "per_question": results,

        "scope": (
            "These metrics evaluate manually labeled "
            "candidate passage pools. They are not "
            "full-PDF retrieval accuracy measurements "
            "unless all document passages were included "
            "and judged."
        ),
    }


# ============================================================
# 5. CSV EXPORT
# ============================================================

def _csv_bytes(rows):

    if not rows:
        return b""

    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        fieldnames=list(rows[0].keys()),
    )

    writer.writeheader()
    writer.writerows(rows)

    return buffer.getvalue().encode("utf-8-sig")


# ============================================================
# 6. STREAMLIT EVALUATION INTERFACE
# ============================================================

def render_model_evaluation(
    extraction,
    client_factory,
):
    """Render optional Phase 2 evaluation dashboards.

    client_factory is passed from research_workspace.py.
    Never import the main Streamlit application here.
    """

    import streamlit as st

    with st.expander(
        "Model Evaluation — SciBERT and BGE",
        expanded=False,
    ):

        st.caption(
            "Evaluate your trained SciBERT and BGE models. "
            "These metrics measure PaperLens model performance, "
            "not evaluation metrics reported by the research paper."
        )

        scibert_tab = st.container()

        # ----------------------------------------------------
        # SCIBERT EVALUATION TAB
        # ----------------------------------------------------

        with scibert_tab:

            st.markdown(
                "#### SciBERT Classification Evaluation"
            )

            st.caption(
                "Upload the original CSAbstruct test CSV, "
                "or your combined labeled CSV containing "
                "a split column."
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
                "Evaluate Trained SciBERT",
                key="paperlens_run_scibert_eval",
            ):

                try:

                    if uploaded is None:
                        raise ValueError(
                            "Please upload the labeled test CSV."
                        )

                    text = uploaded.getvalue().decode(
                        "utf-8-sig"
                    )

                    rows = list(
                        csv.DictReader(
                            io.StringIO(text)
                        )
                    )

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
                                "must be the official "
                                "csabstruct_test CSV."
                            )

                    # FIX:
                    # Use the existing connection supplied by
                    # research_workspace.py.
                    # Do not import the Streamlit app again.

                    client = client_factory()

                    status = client.status()

                    if not status.get("scibert_ready"):
                        raise ValueError(
                            "Fine-tuned SciBERT is not loaded "
                            "on the connected cloud server."
                        )

                    with st.spinner(
                        "Evaluating SciBERT predictions..."
                    ):

                        report = evaluate_scibert(
                            client,
                            rows,
                            int(sample_limit),
                        )

                    st.session_state[
                        "paperlens_scibert_eval_report"
                    ] = report

                except Exception as exc:

                    st.error(
                        "SciBERT evaluation failed: "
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

                st.markdown("**Per-Class Evaluation**")

                st.dataframe(
                    report["per_class"],
                    use_container_width=True,
                    hide_index=True,
                )

                st.markdown("**Confusion Matrix**")

                st.dataframe(
                    report["confusion"],
                    use_container_width=True,
                    hide_index=True,
                )

                st.caption(
                    report["evaluation_note"]
                )

                st.download_button(
                    "Download SciBERT Evaluation JSON",
                    json.dumps(
                        report,
                        indent=2,
                    ),
                    file_name="scibert_evaluation.json",
                    mime="application/json",
                    key="paperlens_export_scibert_eval",
                )

        