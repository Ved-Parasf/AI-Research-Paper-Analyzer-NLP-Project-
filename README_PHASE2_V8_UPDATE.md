# PaperLens — Phase 2 v8 (10 Fields + Formula Candidates + Duplicate Cleanup)

This is a **patch for the existing working PaperLens project**, not a standalone
app. It replaces three existing Python files and adds one new Python module.
It preserves Phase 1, saved PDFs, Phase 3, Phase 4, RAG and Colab configuration.

## What's new

The expanded Phase 2 shows exactly ten headings:

1. Research Problem
2. Research Objectives and Contributions
3. Proposed Methodology and Algorithms
4. Mathematical Equations and Formulas
5. Datasets Used
6. Experimental Setup
7. Evaluation Metrics
8. Key Results and Findings
9. Limitations
10. Future Work

The Phase 2 JSON retains original names such as `Methodology and Algorithms`,
`Datasets`, and `Reported Results` so old summary/comparison code keeps working.

- Adds source-first evidence for objectives, experiments, and explicitly stated
  future-work directions. Qwen can interpret those sections **only when original
  evidence is found**. They are not fabricated for papers lacking future work.
- Extracts **candidate** equations literally from the already saved Phase-1
  page text. Shows original lines and page numbers. No invented LaTeX is
  generated; broken formulas can be omitted. Verify all math against the PDF.
- Collapses repeated numerical statements for the *same* percentage, dataset
  and result type at display time, keeping relevant source pages. Raw saved
  source records remain untouched and accessible.
- Withholds the known `103-layer` source-extraction artifact (ResNet `10^3`
  flattened) from asserted result statements. The raw extract stays in the JSON.
- Adds a conservative negation guard for explicit contradictory statements
  like "we use no maxout/dropout" vs "the authors applied dropout". This is
  NOT comprehensive scientific entailment validation.
- Does **not** add a Phase 4 paper-to-paper comparison to Phase 2.

## Install in the ORIGINAL working project folder (Windows PowerShell)

1. Save `PaperLens_Phase2_v8_PATCH.zip` to `Downloads`.
2. Open your **original complete PaperLens folder** in VS Code (the one that
   contains `workspace_style.py` and `workspace_gemini.py`).
3. Stop Streamlit with Ctrl+C.
4. Back up the three existing files:

```powershell
New-Item -ItemType Directory -Force .\backup_before_v8 | Out-Null
Copy-Item .\research_workspace.py, .\workspace_open_models.py, .\workspace_phase2_presentation.py .\backup_before_v8\
```

5. In the same project directory, install the patch:

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\PaperLens_Phase2_v8_PATCH.zip" -DestinationPath . -Force
```

6. Launch PaperLens:

```powershell
python -m streamlit run research_workspace.py
```

7. Leave Colab Qwen3-8B/Gradio running. In PaperLens, check cloud status,
   select your ResNet or BERT paper and click **Regenerate Key Information**.
   Previously saved Phase 2 JSON files still contain the old six fields.

**Do not** open the extracted patch as its own VS Code project.

## Testing and limits

45 offline pytest checks passed including all prior tests, equations,
new headings, deduplication and known negation contradiction. The private
Gradio server and your Windows Streamlit runtime have not been tested here.
Model output still requires scientific review: page provenance and number
checks alone do not prove every sentence true.
