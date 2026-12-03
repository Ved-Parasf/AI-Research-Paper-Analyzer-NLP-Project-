# PaperLens — Complete Project (v9)

**Project title:** AI Research Paper Analyzer (PaperLens)

This is the **full working source project**, not a patch. It combines the previous integrated Streamlit workspace, its five application features, Phase 2 v6–v8 and Point 1 refinements, cloud Qwen/BGE notebook, optional SciBERT training notebook, and the new Phase 2 domain-generalization improvements. **Phase 1 and Phase 3 were not rewritten.**

## What changed in v9 — Phase 2 only

- Reuses **explicit Phase 1 metadata** (title/authors) when present. When the Phase 1 JSON contains only page text, a separate Phase 2 fallback reads the existing Phase 1 text and handles journal bylines separated with middle dots. The original Phase 1 program remains untouched.
- Uses **actual section headings** discovered in the document to retrieve evidence. Handles `Abstract` appearing on the same line as body text, running headers and wrapped lines from two-column publications.
- Learns a **document terminology profile** from the paper's own abstract, title and section headings; evidence retrieval is not restricted to NLP/CV keyword lists.
- Finds explicitly named **datasets OR data sources**, and reported **measurements/indicators** that are not conventional machine-learning accuracy metrics.
- Gets complete, page-located original passages before passing the evidence to Qwen. Previous numerical, negation, comparison and page-link safeguards remain in place. AI prose is withheld if those safeguards fail.
- Adds source-grounded **numerical result sentences** in scenario/modeling studies, while retaining the earlier result extractor for normal benchmark studies.
- Updates only the **Experimental Setup prompt** to accommodate simulations, measurements and study designs without implying every paper trains a neural network.

**Model training status:** SciBERT has **not** been fine-tuned or integrated. The optional training notebook is included for the later planned step, but v9 does not claim completed training.

## Folder contents

- `research_workspace.py`: the Streamlit app
- `workspace_phase1.py`: existing PDF Phase 1 (unchanged)
- `workspace_engines/`: existing information extraction and Phase 3 engines (unchanged)
- `workspace_phase2_enrichment.py`, `workspace_phase2_presentation.py`: existing earlier Phase 2 fixes (unchanged)
- `workspace_phase2_general.py`: **new** heading-aware, cross-domain evidence layer
- `workspace_open_models.py`: Qwen/BGE integration (minor generic-study prompt improvement)
- `workspace_style.py`, `workspace_ui.py`, `workspace_gemini.py`, `workspace_features.py`: existing UI and other features
- `cloud/`: Qwen/BGE Colab and LED baseline notebooks
- `training/`: SciBERT Kaggle notebook and optional label template
- `tests/`: 44 offline tests
- `data/`: initially empty folders for your own uploaded PDFs and saved analyses

## Installation on Windows 10 (VS Code)

1. Download `PaperLens_Complete_v9.zip` into **Downloads**.
2. **Extract All**. Open the *inner* `PaperLens_Complete_v9` folder containing `research_workspace.py` in VS Code. **Do not run Python inside the ZIP.**
3. Open VS Code Terminal (PowerShell), then run:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r workspace_requirements.txt
python -m streamlit run research_workspace.py
```

If PowerShell disallows activation, use these commands without activating:

```powershell
.\venv\Scripts\python.exe -m pip install -r workspace_requirements.txt
.\venv\Scripts\python.exe -m streamlit run research_workspace.py
```

4. Browse to `http://localhost:8501` if Streamlit does not open automatically.

### Preserve your old papers and previously saved results

The ZIP cannot automatically contain your **private local** `data/` folder. Do not delete your existing original PaperLens project. After extracting v9, copy the *contents* of the old project's `data/` directory into this new project's `data/` directory (including `processed`, `pdfs`, `extracted_info_hybrid` and `summaries_phase3_abstractive`). Keep backups of both folders. **Your old project is not overwritten by installing v9 in a new folder.**

### Connect the cloud models

Use the existing `cloud/01_remote_qwen_bge_colab.ipynb` on a permitted GPU session. The notebook now carries the earlier Gradio token/temperature fixes and uses recent Transformers. Enter its current temporary HTTPS URL and your private credentials **in PaperLens's sidebar**. No URL, passwords, trained models or GPU time are included in the ZIP. If the free GPU quota is exhausted, source-based Phase 2 can still run, but Qwen-generated explanations will be unavailable.

## Test Phase 2

- Choose your already uploaded **ResNet** or **BERT** paper; regenerate to check unchanged scientific extraction behavior.
- Try a different domain, such as the Scientific Reports environmental-impact paper. You should now see author names when available from Phase 1, objectives, method evidence, datasets/data sources, measures, numerical results and limitations instead of empty fields.
- Review **source passage links** carefully, especially mathematical notation, negations, numerical comparisons and projections. The evidence checker verifies quotation location and selected mechanical constraints, **not full scientific truth**.

### Tests run for this release

- `python -m pytest -q tests` — **44 offline tests passed**.
- A local source-first pipeline test using the user's 21-page environmental-impact PDF and the **unchanged actual Phase 1 extractor** recovered the full title, six authors, NegaOctet/EcoInvent data sources, environmental measurements, section-linked methodology, limitations and numerical findings including 24.4× and 3.9 GWh.
- No live Qwen or Colab inference test was performed for this ZIP; Qwen output and runtime availability still require testing in your setup.

## What is intentionally NOT in this release

No new SciBERT dataset/training, no modified Phase 3 or Phase 4, no universal equation reconstruction, no public cloud deployment, and no saved private API credentials. Some scanned PDFs require OCR, and complex mathematical formulas may need manual verification.
