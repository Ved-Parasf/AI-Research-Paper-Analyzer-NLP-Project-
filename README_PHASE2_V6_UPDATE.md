# PaperLens — Phase 2 Scientific Quality Update (v6)

This update addresses the exact problems seen in the ResNet information-extraction screenshot. The earlier Phase 1 PDF pipeline, the original hybrid field extractor, PDF table processing, Streamlit theme, Qwen3-8B/BGE remote API names, Phase 3, RAG and comparison features have **not** been rewritten.

## What changed

1. **Scientific explanations first** — when a Qwen/Gemini draft has passed the existing evidence-ID, quoted-passage, relevance and numeric checks **and** its quote can be found on the stated Phase 1 PDF page, the UI displays its concise scientific explanation above the sources. If the draft fails any check, the UI shows clearly identified source extracts instead of passing off unchecked AI prose as verified.
2. **Readable methods** — multi-passage method extracts are separated, keep their own PDF page numbers and preserve equations (for example `F(x) = H(x) − x`). The Qwen prompt requests one or two fluent scientific sentences rather than copying lists of original quotes.
3. **Separate numeric findings** — findings from the prose are listed separately, preserving each original metric, model, dataset, evaluation split and PDF page. Values from PDF tables remain in a separate review-required table; no score is silently moved between settings.
4. **Evidence audit** — links to source passages are matched against the same page in the extracted original PDF text. Every result is flagged as located or needs manual review, and an **Evidence Audit CSV** can be downloaded. This is **textual provenance verification only**: it does not prove scientific truth or numerical attribution.
5. **Qwen source-first results** — successful Qwen interpretations are stored separately from the original Phase 2 field values; they do not overwrite source-extracted Research Problem or Limitations. Existing saved JSON outputs can be viewed in the updated display, and new extracts will use the refined prompt.
6. **Colab fixes preserved for fresh sessions** — the bundled notebook includes the corrected `input_ids`/`attention_mask` generation code, accepts PaperLens temperature `0.05`, uses a current `bitsandbytes` version constraint, displays errors and calls Gradio `launch()` once. Your **already-running Colab notebook does not need to restart** for these UI changes.

## Minimal update for your current PaperLens folder (recommended)

1. Keep the Google Colab Qwen/BGE notebook running while you test. You do **not** need to reinstall Qwen or rerun its model-loading cell.
2. Open VS Code in the existing folder that contains `research_workspace.py`.
3. Stop Streamlit (`Ctrl+C`) and make a backup:

```powershell
Copy-Item .\research_workspace.py .\research_workspace_before_v6.py
```

4. Download **PaperLens_Phase2_v6_PATCH.zip** and place it in Windows Downloads. In the VS Code terminal, run:

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\PaperLens_Phase2_v6_PATCH.zip" -DestinationPath . -Force
```

The patch changes only `research_workspace.py`, `workspace_phase2_presentation.py`, `workspace_open_models.py` and `workspace_gemini.py`, plus documentation. It does **not** replace your PDF/JSON data, Phase 1, original Phase 2 and Phase 3 engines, or any other app features. If you previously changed these four specific files by hand, review your backup before overwriting.

5. Start the app:

```powershell
python -m streamlit run research_workspace.py
```

6. Open the already-extracted ResNet paper in **02 Key Information**. The new presentation works on saved extractions immediately. To apply the updated Qwen prompt and record fresh interpretations, click **Regenerate Key Information** and keep your live authenticated Gradio connection configured in the sidebar.

7. Check **Research Problem**, **Methodology and Algorithms**, **Reported Results**, **Limitations**, and download **Phase 2 Evidence Audit (CSV)**. A source quotation that cannot be matched is marked for manual review instead of being called validated.

## If you want the complete workspace instead

**PaperLens_Open_Models_v6_FULL.zip** has every v5 file with these changes and a corrected Colab notebook. **Back up your current `research_workspace.py`, `workspace_open_models.py`, `workspace_gemini.py`, notebooks and `data/` folder before extracting the full ZIP.** The full ZIP has no `data/` folder, but do not overwrite a newer local implementation without comparing it.

## What is verified, and what is not

- All **offline tests** run against synthetic research-paper excerpts and simulated cloud responses: `python -m pytest -q tests`.
- Tested display logic for individual result pages, separate numerical claims, equation preservation, quote/page matching, rejection of invented numbers, and preservation of source extraction.
- No real Google Colab GPU or Gradio endpoint is available in the test environment; **retest once with your running Qwen3-8B** in PaperLens.
- The evidence audit is a textual check, not a scientific correctness score; a claim could contain incorrect interpretation despite a matched source quote.
- SciBERT still requires genuine fine-tuning before its status can be `True`.
