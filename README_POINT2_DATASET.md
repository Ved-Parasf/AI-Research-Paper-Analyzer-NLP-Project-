# Point 2 — Prepare the labeled SciBERT dataset (NO TRAINING YET)

This folder now has a reproducible download-and-conversion program for the **real, human-labeled CSAbstruct dataset** (AllenAI). It contains **2,189 annotated computer-science abstracts** with sentence-level roles: `Background`, `Objective`, `Method`, `Result`, `Other`. The dataset was created by Cohan et al. (2019), *Pretrained Language Models for Sequential Sentence Classification*. Source [HF dataset card](https://huggingface.co/datasets/allenai/csabstruct); [GitHub repository](https://github.com/allenai/sequential_sentence_classification); source repository license: Apache-2.0.

## One command on your Windows VS Code terminal

From the **inner project folder** containing `research_workspace.py`, run:

```powershell
python training\prepare_csabstruct.py
```

**Internet is required for the initial download.** The preparation script uses only Python's standard library. It fetches the AllenAI-author-released `train.jsonl`, `dev.jsonl` and `test.jsonl` files (no synthetic passages), verifies matching sentence and label arrays, preserves the official train/validation/test partitions, and produces:

- `training/datasets/csabstruct/csabstruct_train.csv`
- `training/datasets/csabstruct/csabstruct_validation.csv`
- `training/datasets/csabstruct/csabstruct_test.csv`
- `training/datasets/csabstruct/paperlens_labels.csv` (all rows with a `split` column)
- `training/datasets/csabstruct/dataset_manifest.json` (source URLs, SHA256 checksums and actual row/label counts)
- `training/datasets/csabstruct/raw/` original JSONL files

Each row contains `paper_id`, `text`, `label`, `split`, `sentence_index`, `confidence`, `source_abstract_id`, `original_label`, `source_dataset`. The `paper_id` is derived from source split + original row index because the source uses a repeated `abstract_id` value. This prevents group confusion. The dataset converter does **not** infer labels: each comes directly from the source annotations.

**No dataset rows are bundled in this ZIP.** Due to internet restrictions in the packaging environment, source downloads could not be completed here. Run the command above on your internet-connected laptop to obtain the actual dataset. If download fails, the program prints the original URL and error; it does not silently make up data.

## How this fits PaperLens

CSAbstruct provides **five abstract-sentence roles, not all ten Phase 2 headings**. It can train SciBERT to help identify research background, objectives, methods and results; BGE and Qwen remain responsible for finer-grained retrieval and scientific interpretation. The dataset has few explicit labels for **datasets, metrics, equations, limitations and future work**, so a classifier trained on CSAbstruct cannot automatically identify those ten fields. A future, additional *manually annotated* dataset would be needed for direct ten-field classification. We will assess whether SciBERT adds value during Point 4.

For Point 3, the existing `training/02_train_scibert_kaggle.ipynb` has been **configured** to read the five labels and official splits; **it has NOT been run**. Kaggle GPU and Internet access are subject to account settings and limits. Attach `paperlens_labels.csv` as a Kaggle dataset when beginning Point 3.

## Citation

Cohan, A., Beltagy, I., King, D., Dalvi, B., & Weld, D. (2019). *Pretrained Language Models for Sequential Sentence Classification*. EMNLP. https://aclanthology.org/D19-1383/
