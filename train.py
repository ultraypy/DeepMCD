import os
import argparse
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, ConcatDataset

from model import BertMultiTaskDeconv

def load_pseudo_dataset(pt_path):
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"Dataset file not found: {pt_path}")
    data = torch.load(pt_path, map_location='cpu')
    return {
        'bulk': data['bulk_data'].float(),
        'cell': data['true_cell_props'].float(),
        'pcd': data['true_pcd_props'].float(),
        'cell_types': data['cell_types'],
        'pcd_types': data['pcd_types'],
        'gene_names': data.get('gene_names'),
    }

def evaluate(model, dataloader, device):
    model.eval()
    mse_cell, mse_pcd, count = 0.0, 0.0, 0
    criterion = nn.MSELoss(reduction='sum')
    with torch.no_grad():
        for xb, y_cell, y_pcd in dataloader:
            xb, y_cell, y_pcd = xb.to(device), y_cell.to(device), y_pcd.to(device)
            pred_cell, pred_pcd = model(xb)
            mse_cell += criterion(pred_cell, y_cell).item()
            mse_pcd += criterion(pred_pcd, y_pcd).item()
            count += xb.size(0)
    if count == 0: 
        return 0, 0
    return mse_cell / count, mse_pcd / count

def main():
    parser = argparse.ArgumentParser(description="Train Deconvolution Model")
    parser.add_argument('--train_pt', type=str, default='train_data.pt', help='Path to training dataset')
    parser.add_argument('--val_pt', type=str, default='val_data.pt', help='Path to validation dataset')
    parser.add_argument('--output', type=str, default='best_model.pt', help='Output model path')
    parser.add_argument('--epochs', type=int, default=150, help='Maximum training epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load Data
    print('Loading datasets...')
    train_data = load_pseudo_dataset(args.train_pt)
    val_data = load_pseudo_dataset(args.val_pt)

    train_ds = TensorDataset(train_data['bulk'], train_data['cell'], train_data['pcd'])
    val_ds = TensorDataset(val_data['bulk'], val_data['cell'], val_data['pcd'])
    
    # We combine train and val for broader bulk generation but monitor only on val_ds convergence.
    combined_train_ds = ConcatDataset([train_ds, val_ds])
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    monitor_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Initialize Model
    model = BertMultiTaskDeconv(
        input_dim=train_data['bulk'].shape[1],
        num_cell_types=len(train_data['cell_types']),
        num_pcd_types=len(train_data['pcd_types']),
        d_model=256,
        num_tokens_per_task=10
    ).to(device)

    # Automatically learned multi-task weights (Uncertainty Weighting)
    log_vars = nn.Parameter(torch.zeros(2, device=device))
    optimizer = optim.AdamW(list(model.parameters()) + [log_vars], lr=args.lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    best_loss = float('inf')
    patience_counter = 0
    best_state = None

    print("Starting training...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        
        for xb, y_cell, y_pcd in train_loader:
            xb, y_cell, y_pcd = xb.to(device), y_cell.to(device), y_pcd.to(device)

            optimizer.zero_grad()
            pred_cell, pred_pcd = model(xb)
            
            loss_cell = criterion(pred_cell, y_cell)
            loss_pcd = criterion(pred_pcd, y_pcd)
            
            w_cell = torch.exp(-log_vars[0])
            w_pcd = torch.exp(-log_vars[1])
            loss = (w_cell * loss_cell + log_vars[0]) + (w_pcd * loss_pcd + log_vars[1])
            
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(train_ds)
        
        # Validation monitoring
        val_cell_mse, val_pcd_mse = evaluate(model, monitor_loader, device)
        val_loss = val_cell_mse + val_pcd_mse
        
        print(f"Epoch {epoch:03d}/{args.epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} (Cell: {val_cell_mse:.4f} PCD: {val_pcd_mse:.4f})")
        
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            best_state = {
                'model_state': copy.deepcopy(model.state_dict()),
                'log_vars': copy.deepcopy(log_vars.detach()),
                'epoch': epoch,
                'cell_types': train_data['cell_types'],
                'pcd_types': train_data['pcd_types'],
                'gene_names': train_data['gene_names']
            }
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print("Early stopping triggered!")
                break

    if best_state is not None:
        torch.save(best_state, args.output)
        print(f"Best model (Epoch {best_state['epoch']}) saved to {args.output}")

if __name__ == '__main__':
    main()
