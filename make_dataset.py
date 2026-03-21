import os
import argparse
import numpy as np
import pandas as pd
import torch
import scanpy as sc
from scipy import sparse

def prepare_expression_matrix(adata_obj, cell_type_key='cell_type', pcd_key='pcd', n_features=4096, target_sum=1e4, seed=42):
    """
    Filter and normalize single-cell expression matrix, extracting highly variable genes.
    """
    print("Preparing expression matrix...")
    rng = np.random.default_rng(seed)
    mask = adata_obj.obs[cell_type_key].notna() & adata_obj.obs[pcd_key].notna()
    adata_filtered = adata_obj[mask].copy()
    
    sc.pp.highly_variable_genes(
        adata_filtered,
        n_top_genes=min(n_features, adata_filtered.n_vars),
        flavor='seurat_v3',
        subset=False,
        inplace=False
    )
    
    hvg_info = adata_filtered.var['highly_variable']
    feature_genes = adata_filtered.var_names[hvg_info].tolist()
    
    # Pad to exact n_features if necessary
    if len(feature_genes) < n_features:
        extra = adata_filtered.var_names.difference(feature_genes).tolist()
        rng.shuffle(extra)
        feature_genes += extra[: max(0, n_features - len(feature_genes))]
        
    adata_feat = adata_filtered[:, feature_genes].copy()
    sc.pp.normalize_total(adata_feat, target_sum=target_sum)
    sc.pp.log1p(adata_feat)
    
    expr_matrix = adata_feat.X
    if sparse.issparse(expr_matrix):
        expr_matrix = expr_matrix.tocsr()
    else:
        expr_matrix = np.asarray(expr_matrix)
        
    cell_labels = adata_feat.obs[cell_type_key].astype(str).to_numpy()
    pcd_labels = adata_feat.obs[pcd_key].astype(str).to_numpy()
    
    cell_categories = list(pd.Categorical(cell_labels).categories)
    pcd_categories = list(pd.Categorical(pcd_labels).categories)
    
    print(f"Extracted {expr_matrix.shape[0]} cells and {len(feature_genes)} genes.")
    return expr_matrix, feature_genes, cell_labels, pcd_labels, cell_categories, pcd_categories


def build_pseudo_bulk_dataset(expr_matrix, cell_labels, pcd_labels, cell_categories, pcd_categories,
                              n_samples=3000, min_cells=200, max_cells=2000,
                              noise_std=0.02, seed=42, gene_names=None):
    """
    Aggregate random subsets of cells into pseudo-bulk samples to train the deconvolution model.
    """
    print(f"Building pseudo-bulk dataset with {n_samples} samples...")
    rng = np.random.default_rng(seed)
    n_cells = expr_matrix.shape[0]
    n_genes = expr_matrix.shape[1]
    
    bulk_data = np.zeros((n_samples, n_genes), dtype=np.float32)
    cell_props = np.zeros((n_samples, len(cell_categories)), dtype=np.float32)
    pcd_props = np.zeros((n_samples, len(pcd_categories)), dtype=np.float32)
    
    for i in range(n_samples):
        sample_size = int(rng.integers(min_cells, max_cells + 1))
        sample_size = min(sample_size, n_cells)
        indices = rng.choice(n_cells, size=sample_size, replace=False)
        subset = expr_matrix[indices]
        
        if sparse.issparse(subset):
            vec = np.asarray(subset.mean(axis=0)).ravel()
        else:
            vec = subset.mean(axis=0)
            
        if noise_std and noise_std > 0:
            vec += rng.normal(0, noise_std, size=vec.shape)
        vec = np.clip(vec, a_min=0, a_max=None).astype(np.float32)
        bulk_data[i] = vec
        
        # Calculate Ground Truth Proportions
        cell_counts = pd.Series(cell_labels[indices]).value_counts()
        cell_vec = cell_counts.reindex(cell_categories, fill_value=0).to_numpy(dtype=np.float32)
        cell_vec = cell_vec / max(cell_vec.sum(), 1e-8)
        cell_props[i] = cell_vec
        
        pcd_counts = pd.Series(pcd_labels[indices]).value_counts()
        pcd_vec = pcd_counts.reindex(pcd_categories, fill_value=0).to_numpy(dtype=np.float32)
        pcd_vec = pcd_vec / max(pcd_vec.sum(), 1e-8)
        pcd_props[i] = pcd_vec

    if pcd_categories is not None:
        for i in range(len(pcd_categories)):
            if 'oxciptosis' in pcd_categories[i].lower() or 'oxiptosis' in pcd_categories[i].lower():
                pcd_categories[i] = 'Oxeiptosis'
            elif 'parthatos' in pcd_categories[i].lower() or 'parthantos' in pcd_categories[i].lower():
                pcd_categories[i] = 'Parthanatos'
                
    dataset = {
        'bulk_data': torch.from_numpy(bulk_data),
        'true_cell_props': torch.from_numpy(cell_props),
        'true_pcd_props': torch.from_numpy(pcd_props),
        'cell_types': cell_categories,
        'pcd_types': pcd_categories,
        'gene_names': gene_names if gene_names is not None else None
    }
    return dataset


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Create Pseudo-bulk Dataset from single-cell data")
    parser.add_argument('--input', type=str, required=True, help="Input single-cell AnnData (.h5ad) path")
    parser.add_argument('--out_dir', type=str, default='.', help="Directory to save .pt datasets")
    args = parser.parse_args()

    print(f"Loading single cell data from {args.input}")
    adata = sc.read_h5ad(args.input)

    # 1. Feature Selection & Normalization
    expr_matrix, feature_genes, cell_labels, pcd_labels, cell_categories, pcd_categories = prepare_expression_matrix(
        adata_obj=adata,
        cell_type_key='cell_type',
        pcd_key='pcd', 
        n_features=4096,
        target_sum=1e4,
        seed=42
    )

    # 2. Build Train Dataset
    train_dataset = build_pseudo_bulk_dataset(
        expr_matrix, cell_labels, pcd_labels, cell_categories, pcd_categories,
        n_samples=4000, min_cells=300, max_cells=2000, seed=2024, gene_names=feature_genes
    )
    
    # 3. Build Validation Dataset
    val_dataset = build_pseudo_bulk_dataset(
        expr_matrix, cell_labels, pcd_labels, cell_categories, pcd_categories,
        n_samples=800, min_cells=300, max_cells=2000, seed=4242, gene_names=feature_genes
    )

    train_out = os.path.join(args.out_dir, 'train_data.pt')
    val_out = os.path.join(args.out_dir, 'val_data.pt')
    
    torch.save(train_dataset, train_out)
    torch.save(val_dataset, val_out)
    
    print(f"Succesfully generated data:")
    print(f"  Train: {train_out} ({train_dataset['bulk_data'].shape[0]} samples)")
    print(f"  Val:   {val_out} ({val_dataset['bulk_data'].shape[0]} samples)")
