import torch
import torch.nn as nn
import torch.nn.functional as F

class EncoderBlock(nn.Module):
    def __init__(self, in_dim, out_dim, do_rates):
        super(EncoderBlock, self).__init__()
        self.layer = nn.Sequential(nn.Linear(in_dim, out_dim),
                                   nn.LeakyReLU(0.2, inplace=True),
                                   nn.Dropout(p=do_rates, inplace=False))

    def forward(self, x):
        out = self.layer(x)
        return out


class BertMultiTaskDeconv(nn.Module):
    """
    BERT-based Multi-Task Deconvolution Model.
    Predicts cell-type proportions and cell death (PCD) pathway scores from bulk RNA-seq.
    """
    def __init__(self, input_dim=4096, num_cell_types=10, num_pcd_types=13, d_model=256, num_tokens_per_task=10):
        super(BertMultiTaskDeconv, self).__init__()
        
        self.num_cell_types = num_cell_types
        self.num_pcd_types = num_pcd_types
        self.d_model = d_model
        self.num_tokens_per_task = num_tokens_per_task
        
        # Sequence length: 2 CLS tokens + (Task A tokens) + (Task B tokens)
        self.seq_length = 2 + num_tokens_per_task * 2
        
        # Features Extraction (MLPs to generate patch tokens)
        self.task_a_mlp = EncoderBlock(input_dim, self.num_tokens_per_task * d_model, do_rates=0.1)
        self.task_b_mlp = EncoderBlock(input_dim, self.num_tokens_per_task * d_model, do_rates=0.1)
        
        # CLS Tokens
        self.cls_cell = nn.Parameter(torch.randn(1, 1, d_model))
        self.cls_pcd = nn.Parameter(torch.randn(1, 1, d_model))
        
        # Position Embeddings
        self.position_embeddings = nn.Parameter(torch.randn(1, self.seq_length, d_model))
        
        # Type Embeddings
        self.token_type_embeddings = nn.Embedding(num_embeddings=3, embedding_dim=d_model)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=8,             
            dim_feedforward=1024, 
            activation="gelu",   
            batch_first=True
        )
        self.bert_encoder = nn.TransformerEncoder(encoder_layer, num_layers=12)
        
        # Prediction Heads
        self.head_cell = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, num_cell_types)
        )
        
        self.head_pcd = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.GELU(),
            nn.Linear(128, num_pcd_types)
        )

    def forward(self, x):
        B = x.size(0) 
        device = x.device
        
        # Extract features for patches
        feat_a = self.task_a_mlp(x).view(B, self.num_tokens_per_task, self.d_model)
        feat_b = self.task_b_mlp(x).view(B, self.num_tokens_per_task, self.d_model)
        
        # Expand CLS
        cls_cell_batch = self.cls_cell.expand(B, -1, -1)
        cls_pcd_batch = self.cls_pcd.expand(B, -1, -1)
        
        # Construct Sequence
        seq = torch.cat([cls_cell_batch, cls_pcd_batch, feat_a, feat_b], dim=1)
        
        # Add position embeddings
        bert_input = seq + self.position_embeddings
        
        # Transformer forward
        bert_output = self.bert_encoder(bert_input)
        
        # Extract CLS token features
        out_cls_cell = bert_output[:, 0, :]  
        out_cls_pcd = bert_output[:, 1, :]   
        
        # Predict Proportions and Scores
        pred_cell_prop = F.softmax(self.head_cell(out_cls_cell), dim=-1)
        pred_pcd_scores = torch.softmax(self.head_pcd(out_cls_pcd), dim=-1)

        return pred_cell_prop, pred_pcd_scores
