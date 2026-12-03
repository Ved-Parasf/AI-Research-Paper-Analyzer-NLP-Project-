# PaperLens — Complete Project (Point 2 update)

**Project title: AI Research Paper Analyzer (PaperLens)**

This is the **complete PaperLens project** based on the prior working v9 release, not a patch. The original Phase 1 extraction, all existing Phase 2 general/retrieval/equation/evidence improvements, Phase 3 and Phase 4, remote Qwen/BGE cloud notebook, and Streamlit interface are retained. Existing user `data/` files from a separate local project are not included.

## Two focused updates

### A. More informative Phase 2 AI explanations

In `workspace_open_models.py` the Qwen prompt now aims for **100–150 words per eligible explanatory field when the retrieved PDF evidence supports that much information** (up to 170 words for methodology/experimental setup). Per-field maximum generated tokens are increased from 250/340 to 410/500. The source passage checks, numerical comparisons, and fallbacks remain enabled. The four source-derived fields (datasets, equations, metrics, results) stay structured and are **not** padded with AI prose. Longer output may cost more GPU time and can still be withheld if validation fails.

### B. Point 2 — reproducible SciBERT labeled dataset preparation

The official AllenAI CSAbstruct dataset contains 2,189 human-annotated computer-science paper abstracts, split into train/dev/test, with **five actual source labels**: Background, Objective, Method, Result, Other. We use these labels unchanged rather than inventing categories. The preparation script (`training/prepare_csabstruct.py`) downloads the source JSONL, checks that each sentence has a source label, generates split-preserving CSVs, and produces checksums/provenance. No SciBERT fine-tuning, hyperparameter experiments, new accuracy scores, or live checkpoint integration has been performed.

**Crucial scope distinction:** CSAbstruct annotates abstract sentence roles, not all ten PaperLens scientific information headings. Later in Point 4, SciBERT will be evaluated as an auxiliary classifier alongside BGE and Qwen; it does not replace those systems.

## Start the existing full application on Windows 10

1. Extract the ZIP in Downloads. **Open the extracted folder that contains `research_workspace.py` in VS Code.** This ZIP is flat at the root, so normal Windows Extract All does not create an extra nested project folder inside it.
2. In the VS Code terminal (PowerShell) run:

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r workspace_requirements.txt
.\venv\Scripts\python.exe -m streamlit run research_workspace.py
```

3. Check `http://localhost:8501` if the app does not open automatically.
4. If you have papers/results in your previous v9 project, **copy the contents of your old `data` folder to the new `data` folder**, keeping the old project as a backup. Do not delete the old project.
5. For remote Qwen, run your own cloud notebook, obtain a fresh temporary Gradio HTTPS URL and credentials, and connect them in the existing sidebar. This ZIP contains no credentials or GPU model weights.

## Prepare real SciBERT dataset (Point 2)

No GPU or virtual environment is required for the dataset prep itself. Internet must be accessible on your computer. In the project folder, run:

```powershell
python training\prepare_csabstruct.py
```

After the script completes, inspect:

- `training\datasets\csabstruct\paperlens_labels.csv`
- `training\datasets\csabstruct\csabstruct_train.csv`
- `training\datasets\csabstruct\csabstruct_validation.csv`
- `training\datasets\csabstruct\csabstruct_test.csv`
- `training\datasets\csabstruct\dataset_manifest.json`

**This ZIP does not contain the CSAbstruct dataset bytes.** The packaging runtime cannot fetch external raw files; the script fetches the full authentic dataset when you run it on your internet-connected laptop, and will give a clear error rather than invent data if the download fails. See `training/README_POINT2_DATASET.md` for original source, label definitions, and Kaggle upload instructions.

The included `training/02_train_scibert_kaggle.ipynb` has its *data-loading configuration* aligned to these five labels and official splits, but **training is reserved for Point 3**. Do not run training now.

## Checks

- All **49 offline tests passed**, including the existing v9 suite and new dataset-schema / Qwen-length regression tests.
- This release did **not** run live Colab or Kaggle GPU inference. We cannot promise longer answers in every field when evidence is sparse or Qwen outputs fail source checks.

## Public dataset citation

Cohan et al. (2019), *Pretrained Language Models for Sequential Sentence Classification*. [Dataset](https://huggingface.co/datasets/allenai/csabstruct) · [Source data and code](https://github.com/allenai/sequential_sentence_classification) · [Paper](https://aclanthology.org/D19-1383/). Source repository license Apache-2.0.
