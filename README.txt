This folder contains the PREPARATION SCRIPT OUTPUT only after running:
    python training/prepare_csabstruct.py
The labeled dataset is not embedded in the ZIP; the script downloads the original
CSAbstruct train/dev/test JSONL from the AllenAI public repository.
It then writes original split-preserving CSV files and a provenance manifest.
No SciBERT model is trained by this step.
