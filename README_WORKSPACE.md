# PaperLens v5 — Your own NLP models on remote GPUs

This upgrade retains the previous **PaperLens premium interface**, the existing five connected pages, and the existing source-evidence checking pipeline. It DOES NOT overwrite the original legacy `app.py`, `phase2_*.py`, `phase3_*.py`, or your `data/` folder.

## Agreed architecture

| Component | Model / library | Where it runs | Current state |
|---|---|---|---|
| Phase 1: PDF extraction | PyMuPDF + existing layout-aware preprocessing | Your laptop | Preserved and integrated |
| Phase 2: structured source extraction | Original Phase 2 hybrid engine and numerical-source checks | Your laptop | Preserved |
| Phase 2: semantic retrieval | `BAAI/bge-base-en-v1.5` | Remote notebook CPU | Implemented cloud adapter; requires launching notebook |
| Phase 2: passage classification | **Fine-tuned** `allenai/scibert_scivocab_uncased` | Kaggle training GPU; optional remote checkpoint inference | Training notebook provided; **not trained yet** |
| Phase 2: explanation | `Qwen/Qwen3-14B` (or `Qwen/Qwen3-8B` if GPU is smaller) | Remote GPU notebook | Implemented cloud adapter; requires launching notebook |
| Phase 3: scientific summary | Remote Qwen + original Phase 3 v10 evidence validation | Remote generation, laptop checks | Implemented; live GPU accuracy not yet tested |
| Scientific summarization benchmark | `allenai/led-large-16384-arxiv` | Separate remote GPU experiment | Optional example notebook |
| RAG question answering | BGE semantic retrieval + BM25 + Qwen | Remote GPU + existing Python checks | Connected |
| Multi-paper comparison | Original structured extraction, validity checks, optional Qwen explanation | Laptop + remote GPU for explanation | Connected |
| Optional alternative | Google Gemini | Google's API | Existing sidebar support preserved, **not primary** |

**Important:** No API key, paid service, checkpoint or cloud server is included. The notebooks are ready to run, but **no model training, actual remote deployment or real-paper cloud evaluation has been performed for this delivery**. Correct scientific extraction and summarization must be tested on your own PDFs; larger models do not guarantee it.

## 1. Install update in Windows VS Code

Keep your existing Python environment and your existing `data` directory. In PowerShell, move to the directory **containing your existing `research_workspace.py`**, and stop Streamlit with `Ctrl+C`.

Download `PaperLens_Open_Models_v5.zip` into Downloads, then check that it exists:

```powershell
Get-ChildItem "$env:USERPROFILE\Downloads\PaperLens_Open_Models_v5.zip"
```

Extract it **directly into that project directory** (the ZIP has no extra outer folder):

```powershell
Expand-Archive -LiteralPath "$env:USERPROFILE\Downloads\PaperLens_Open_Models_v5.zip" -DestinationPath . -Force
```

Install the small local website/client dependencies:

```powershell
python -m pip install -r .\workspace_requirements.txt
```

Launch the **one connected PaperLens app**:

```powershell
python -m streamlit run research_workspace.py
```

**No Ollama installation or local Qwen model is required for the new cloud workflow.** PyTorch/transformers are installed in the **cloud notebooks**, not as prerequisites for the new local workflow. An older local MiniLM installation can remain untouched.

## 2. Launch YOUR Qwen + BGE on a cloud GPU

Notebook: `cloud/01_remote_qwen_bge_colab.ipynb`.

1. Open [Google Colab](https://colab.research.google.com/), upload the notebook using **File → Upload notebook**, and select **Runtime → Change runtime type → T4 GPU** (or other available GPU).
2. Execute the cells from top to bottom. The model files download from Hugging Face onto the **cloud machine**, not your laptop.
3. The notebook selects **Qwen3-14B if the cloud GPU reports at least 22 GiB VRAM**; otherwise it selects **Qwen3-8B**. The selected model is displayed. This is an adaptive demo choice, **not a claim that 14B is running**.
4. BGE runs on the cloud CPU. If GPU allocation/model download fails, there is no pretending the model is ready; fix the cloud session or use the source-only functions in PaperLens.
5. The last cell asks for a private username and password (minimum 12 characters) and attempts to open a temporary HTTPS Gradio link. Passwords must not be placed in code, Git or your ZIP.
6. Copy the HTTPS URL, username and password into the **Connect your own cloud models** section in PaperLens and press **Check cloud models**. The app displays the **actual model ID** and whether BGE and fine-tuned SciBERT are loaded.
7. Under **GENERATION MODEL**, leave **Your Qwen model (remote GPU)** selected. You can run Phase 2, Phase 3, RAG or generate an optional comparison explanation.

**Cloud limitations:** Google Colab's free GPU sessions are temporary and not guaranteed. Free Colab can terminate or limit sessions used primarily to serve external web UIs. Gradio sharing may therefore fail or be short-lived. This notebook is supplied for **permitted, interactive experimentation**, not 24/7 production deployment. Do not attempt to bypass Colab restrictions. Reliable ongoing access to a 14B model generally needs dedicated GPU hosting, which may be paid. If the tunnel is unavailable, you can still run the notebook interactively, but PaperLens cannot remotely call it until a permitted endpoint is available.

## 3. Fine-tune SciBERT for your academic project

Notebook: `training/02_train_scibert_kaggle.ipynb`.

1. Prepare manually labeled scientific passages in a CSV with **three columns**: `paper_id,text,label`. A blank template is included at `training/paperlens_labels_template.csv`.
2. Use the **seven primary labels**: `Research Problem`, `Methodology and Algorithms`, `Datasets`, `Evaluation Metrics`, `Reported Results`, `Limitations`, `Other`.
3. Label real passages from multiple research PDFs and **hold out entire papers** for evaluation. The notebook requires at least 5 papers and 35 examples; these are only minimum safety checks, **not adequate guarantees of strong performance**. Prefer substantially more annotated papers and balanced categories.
4. Open a [Kaggle Notebook](https://www.kaggle.com/code), enable GPU if available, upload the training notebook and your private CSV dataset, and run the cells.
5. The notebook trains three SciBERT hyperparameter configurations, picks the strongest based on **validation macro-F1**, and then evaluates it **once** on held-out test papers. It also reports a **TF-IDF + logistic regression baseline**. It exports the actual scores and trained checkpoint.
6. To use your model inside PaperLens, upload the trained checkpoint directory to your permitted cloud runtime and set `SCIBERT_CHECKPOINT` in the Qwen notebook, then rerun model-loading and server cells. PaperLens reports **Fine-tuned SciBERT ready: True** only after the checkpoint is loaded.

**SciBERT is pretrained on scientific text, but not automatically a research-field classifier.** It only becomes your trained research-field classifier after these supervised experiments. We deliberately provide no fabricated scores or claim training already took place.

## 4. Optional LED scientific baseline

Notebook: `cloud/03_led_scientific_summary_baseline.ipynb`. Upload a **Phase 1 JSON** with `pages[].cleaned_text` to a remote notebook and run LED-arXiv for a baseline summary. This uses pretrained weights and provides **no proof of scientific accuracy**. Compare output against the original paper and your Qwen summary.

## 5. How the connected pages behave

- **PDF Extraction:** unchanged; stores source text and paper pages; page-number input and readable dark text remain.
- **Key Information:** original hybrid source extraction remains. When the remote notebook is connected, BGE can retrieve evidence, Qwen generates **additional** source-checked interpretations, and a fine-tuned SciBERT checkpoint provides **supplemental** passage classifications. Unsupported claims remain withheld. If the notebook is disconnected, source-based extraction still works.
- **Scientific Summarization:** Qwen writes the overview and five sections. **The existing Phase 3 v10 number, attribution, and provenance checks stay active.** If a section fails verification, it may be withheld; we do not invent fallback AI prose. Summary output is saved without overwriting old files.
- **Research Q&A:** BM25 + optional cloud BGE retrieve passages; Qwen answers with page references; existing basic number/page checks remain. These checks are not full semantic fact-checking.
- **Compare Papers:** original comparison matrix and validity checker; an additional **AI comparison explanation (optional)** can be generated from the displayed structured findings and flags. The explanation is explicitly a draft, **not a verified performance ranking**.
- **Gemini:** stays available as an **optional** alternate generator under the sidebar, not the default engine. Nothing is sent to Google unless you explicitly select and use it.

## 6. Data safety and limitations

The browser password/URL is session-only and is not included in summary JSON. The Gradio link is public on the internet **behind your chosen password**. Source excerpts and research questions will be sent to the cloud computer you control. Avoid confidential/unpublished papers, and do not share the URL/password.

This upgrade makes no promise that a free cloud GPU will remain available, that 14B will fit a particular GPU, that a notebook will produce a stable API, or that model outputs will be scientifically correct. Evaluate against original research papers. Original Phase 1 files, the premium interface, and existing validation modules are preserved.

## 7. Offline checks

From the project folder, after installing `pytest` (if necessary):

```powershell
python -m pytest -q tests
```

These tests use **simulated cloud responses**, and check that previous UI features are present and that source-validation guards still reject fabricated numerical outputs. They do not test model downloads, GPU loading, tunnel creation or real-world summary accuracy.
