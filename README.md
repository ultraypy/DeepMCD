# Cell Death Deconvolution Repository

This repository contains the source code for the deep-learning model designed to infer cell-type proportions and programmed cell death (PCD) pathway scores from bulk RNA-seq data.

## Contents

- **`model.py`**: Model architecture containing the PyTorch definition for the `BertMultiTaskDeconv` model. The model utilizes multi-layer perceptrons (MLP) for feature extraction and a BERT-based transformer encoder to capture non-linear relationships.
- **`make_dataset.py`**: Data simulation methodology. It takes an annotated single-cell reference dataset (`.h5ad`) and constructs mixed pseudo-bulk samples along with the corresponding ground truth for training.  
- **`train.py`**: Training loop with automated multi-task uncertainty weighting and early stopping based on validation MSE.

## Usage

### 1. Build Pseudo-bulk Datasets 

First, generate the training and validation pseudo-bulk tensors (`.pt` files) from your preprocessed, annotated single-cell Anndata file (e.g., `adata_pass.h5ad`):

```bash
python make_dataset.py --input adata_pass.h5ad --out_dir ./
```

*(Note: The Anndata must contain `cell_type` and `pcd` columns in `.obs`, which represent the cell-type identity and dominant cell death pathway respectively.)*

### 2. Train the Model

Once `train_data.pt` and `val_data.pt` are generated, you can train the model from scratch:

```bash
python train.py --train_pt train_data.pt --val_pt val_data.pt --output best_model.pt --epochs 150 --batch_size 128
```

The script will automatically allocate loss weights between cell-type reconstruction and PCD-score prediction, saving the best parameters to `best_model.pt`.

## Requirements

Please see `requirements.txt` for minimal package versions to reproduce the environment.

## License
MIT
