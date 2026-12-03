# PaperLens — Phase 2, Point 1 only

This patch updates the existing Phase 2 source extraction and Qwen explanation checks.
It is NOT a standalone project. Install in the ORIGINAL complete PaperLens folder.

## Changes

1. **Mathematical formulas:** Support full multi-character formula symbols such as `Ws`, retain `F(x) := H(x) − x`, `y = F(x,{Wi}) + x`, and `y = F(x,{Wi}) + Ws x` when literally present on extracted PDF pages. Remove an equation prefix when a longer complete formula on the SAME page was also detected. Equation text is still an imperfect PDF candidate and requires visual review.
2. **Contributions/experimental setup:** A missing new heading can fall back to complete sentences from the same preserved Phase-1 pages. Skip obvious PDF column fragments that end in unfinished clauses (e.g., 'mini-batch size of'). The original Phase-1 text is not rewritten.
3. **Qwen explanations:** Reject clear reversed comparisons between model depths (e.g., claiming a 1202-layer model outperformed the 110-layer model when the evidence says worse), and reject model comparisons not supported by supplied excerpts. Check quoted passages really occur on their stated Phase-1 PDF pages BEFORE sending them to Qwen. Tighten the instruction on comparisons and future-work hypotheses.
4. **Preserved:** Current Qwen3-8B and BGE Gradio endpoints, Phase 1, Phase 3, Phase 4, local PDF/JSON files, saved past analysis and all existing support modules.

## Installation (Windows 10, PowerShell)

Download ZIP to Downloads. Open the original, FULL PaperLens folder in VS Code.
Check `Test-Path .\workspace_style.py` returns `True` to avoid patch-folder launch.
Stop Streamlit with Ctrl+C.

```powershell
New-Item -ItemType Directory -Force .\backup_before_point1 | Out-Null
Copy-Item .\research_workspace.py, .\workspace_open_models.py, .\workspace_phase2_enrichment.py .\backup_before_point1\
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\PaperLens_Phase2_Point1_FIX.zip" -DestinationPath . -Force
python -m streamlit run research_workspace.py
```

Reconnect the current private cloud Gradio URL if needed. Open Key Information Extraction, select the ResNet or BERT paper, and click **Regenerate Key Information**. Re-generating is required: old saved JSONs contain old results. Test the Equation, Objectives, Experimental Setup and Limitations headings.

## Testing and limitations

52 deterministic offline Python tests passed. Live model inference on your personal Colab notebook was not tested. The comparison rules are restricted pattern checks, not complete semantic entailment. Model statements still require scientific review. Do not describe Phase 2 as fully verified.

The remaining agreed project steps are not included here: dataset preparation, SciBERT fine-tuning/hyperparameter trials, and integrating/scoring SciBERT.
