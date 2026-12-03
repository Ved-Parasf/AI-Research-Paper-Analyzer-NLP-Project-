# PaperLens Phase 2 — Qwen Explanation Fix (v7)

This patch fixes the specific issue in v6 where Qwen3-8B can explain a research
paper directly in Colab, but PaperLens displays only copied PDF passages.

## Cause

The former cloud interpreter used a single six-field, 3,000-token JSON response.
It relied on Qwen generating source IDs and exact verbatim quotations, then
withheld explanations when those fields were missing, imperfect or the JSON
was truncated. The model's useful prose could be lost even when the original
PDF information extraction was correct.

## Change

- Ask Qwen separately for short natural-language explanations of **Research
  Problem**, **Methodology and Algorithms**, and **Limitations**, with small
  output limits (250/340/250 tokens) and no generated JSON or source IDs.
- The PaperLens code attaches original PDF citations rather than asking Qwen
  to invent the citation/quotation.
- Preserve all original datasets, metrics, numerical results, and Phase-2
  source extracts. The source record is not replaced by Qwen text.
- A candidate is displayed as a **source-linked Qwen draft** only when there is
  relevant text and no numerical value absent from supplied excerpts. The
  display then checks its linked quotation against the actual numbered page
  in the preserved Phase-1 text. These are limited textual checks, **NOT** a
  scientific-entailment or accuracy guarantee.
- A failed Qwen request for one field does not erase other fields.
- Rejected candidate text remains inspectable under **AI draft withheld by
  evidence checks**. Source extracts remain the fallback.
- No Colab notebook modification, model download, data migration or paid API.

## Install on Windows (PowerShell terminal inside your existing PaperLens folder)

1. Save `PaperLens_Phase2_v7_PATCH.zip` in **Downloads**. Do not extract manually.
2. Stop the existing Streamlit command with `Ctrl+C`.
3. Back up the files being modified:

```powershell
New-Item -ItemType Directory -Force .\backup_before_v7 | Out-Null
Copy-Item .\research_workspace.py, .\workspace_open_models.py, .\workspace_phase2_presentation.py .\backup_before_v7\
```

4. Install the three changed files:

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\PaperLens_Phase2_v7_PATCH.zip" -DestinationPath . -Force
```

5. Run PaperLens:

```powershell
python -m streamlit run research_workspace.py
```

6. Keep Colab Qwen3-8B and Gradio active; in the PaperLens sidebar click
   **Check cloud models**. Open the ResNet paper under **02 Key Information**
   and click **Regenerate Key Information**. Older saved v6 extractions do not
   contain newly generated explanations. This requires a new extraction.
7. Review Research Problem / Methodology / Limitations for "Remote Qwen
   scientific explanation", its original pages, and the supporting quotes.

## Test coverage

The included full project copy passed **37 offline tests** including
source-page checks, false-number rejection, multi-field independent generation,
original-result preservation and existing Phase-3 regressions. The patch was
not tested against your live private Colab endpoint and therefore requires
one real ResNet test in PaperLens.

## Patch contents

- `workspace_open_models.py` (Qwen-specific field prompts and numeric guards)
- `workspace_phase2_presentation.py` (multi-passage PDF-page source checks)
- `research_workspace.py` (clear explanation and source display)
- this README

Do not install the full v6 ZIP after installing this patch; it would restore
older code. This patch assumes the existing v6 PaperLens project is installed.
