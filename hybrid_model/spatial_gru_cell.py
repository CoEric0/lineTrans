"""
SpatialGRUCell - Combines STAEFormer's spatial attention with GRU cell.
Replaces TGCNCell's graph convolution with spatial attention mechanism.

Key differences from TGCNCell:
1. Uses spatial attention instead of graph convolution
2. Explicit separation of spatial feature extraction and GRU update
3. Maintains h_{t-1} spatial features through projection
"""
import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from smodel.STAEformer import SelfAttentionLayer
from hybrid_model.stae_encoder import SingleStepEncoder


class SpatialGRUCell(nn.Module):
    """
    Combines STAEFormer's spatial attention with GRU, replacing TGCNCell.

    Architecture for each time step t:
    1. Generate embedding: x_emb = SingleStepEncoder(x_t)
    2. Extract spatial features: S_t = SpatialAttention(x_emb)
    3. Project hidden state: h_proj = Linear(h_{t-1})
    4. Compute gates: [r_t, u_t] = sigmoid(Linear([S_t, h_proj]))
    5. Compute candidate: c_t = tanh(Linear([S_t, r_t * h_proj]))
    6. Update hidden: h_t = u_t * h_{t-1} + (1 - u_t) * c_t

    Args:
        num_nodes: Number of nodes in the graph
        input_dim: Input feature dimension
        hidden_dim: GRU hidden state dimension
        model_dim: Embedding dimension after SingleStepEncoder
        num_heads: Number of attention heads for spatial attention
        num_layers: Number of spatial attention layers
        feed_forward_dim: Feed-forward dimension in attention layers
        dropout: Dropout rate
        steps_per_day: Number of time steps per day
    """

    def __init__(
        self,
        num_nodes,
        input_dim=3,
        hidden_dim=64,
        model_dim=152,
        num_heads=4,
        num_layers=3,
        feed_forward_dim=256,
        dropout=0.1,
        steps_per_day=288,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.num_layers = num_layers

        # Single-step encoder (generates embedding without spatial attention)
        self.encoder = SingleStepEncoder(
            num_nodes=num_nodes,
            in_steps=12,  # For adaptive embedding size
            steps_per_day=steps_per_day,
            input_dim=input_dim,
            input_embedding_dim=24,
            tod_embedding_dim=24,
            dow_embedding_dim=24,
            spatial_embedding_dim=0,
            adaptive_embedding_dim=80,
        )

        # Spatial attention layers (operate on embedded features)
        self.spatial_attn_layers = nn.ModuleList(
            [
                SelfAttentionLayer(model_dim, feed_forward_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )

        # Hidden state projection: hidden_dim -> model_dim
        self.h_proj = nn.Linear(hidden_dim, model_dim)

        # Reset gate projection for candidate computation: hidden_dim -> model_dim
        self.r_proj = nn.Linear(hidden_dim, model_dim)

        # Gate computation: model_dim * 2 -> hidden_dim * 2
        # Input: concatenated [spatial_features, h_projected]
        self.gate_linear = nn.Linear(model_dim * 2, hidden_dim * 2)

        # Candidate state computation: model_dim * 2 -> hidden_dim
        self.candidate_linear = nn.Linear(model_dim * 2, hidden_dim)

    def forward(self, x_t, h_prev):
        """
        Process a single time step.

        Args:
            x_t: (B, N, input_dim+2) - Current time step input
            h_prev: (B, N, hidden_dim) - Previous hidden state

        Returns:
            h_t: (B, N, hidden_dim) - Current hidden state
        """
        B, N = x_t.shape[:2]

        # 1. Generate embedding for current time step
        x_emb = self.encoder(x_t)  # (B, N, model_dim)

        # 2. Apply spatial attention (along node dimension)
        # SelfAttentionLayer expects (B, ..., length, model_dim) where length is the attention dimension
        # For 3D input (B, N, model_dim), we add a dummy dimension to make it (B, N, 1, model_dim)
        # Then use dim=1 to attend over nodes
        S_t = x_emb.unsqueeze(2)  # (B, N, 1, model_dim)
        for attn in self.spatial_attn_layers:
            S_t = attn(S_t, dim=1)  # (B, N, 1, model_dim), attend over node dimension
        S_t = S_t.squeeze(2)  # (B, N, model_dim)

        # 3. Project previous hidden state to model_dim
        h_proj = self.h_proj(h_prev)  # (B, N, model_dim)

        # 4. Concatenate spatial features and projected hidden state
        combined = torch.cat([S_t, h_proj], dim=-1)  # (B, N, model_dim * 2)

        # 5. Compute gates (reset gate and update gate)
        gates = self.gate_linear(combined)  # (B, N, hidden_dim * 2)
        r, u = torch.chunk(gates, 2, dim=-1)  # Each: (B, N, hidden_dim)
        r = torch.sigmoid(r)
        u = torch.sigmoid(u)

        # 6. Compute candidate hidden state
        # Project r back to model_dim for combining with h_proj
        r_proj = self.r_proj(r)  # (B, N, model_dim)
        c_combined = torch.cat([S_t, r_proj * h_proj], dim=-1)  # (B, N, model_dim * 2)
        c = torch.tanh(self.candidate_linear(c_combined))  # (B, N, hidden_dim)

        # 7. Update hidden state (GRU formula)
        h_t = u * h_prev + (1 - u) * c  # (B, N, hidden_dim)

        return h_t

    @property
    def hyperparameters(self):
        return {
            "num_nodes": self.num_nodes,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "model_dim": self.model_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
        }


if __name__ == "__main__":
    # Test the SpatialGRUCell
    print("Testing SpatialGRUCell...")
    model = SpatialGRUCell(
        num_nodes=170,
        input_dim=3,
        hidden_dim=64,
        model_dim=152,
        num_heads=4,
        num_layers=3,
    )

    # Test single time step
    x_t = torch.randn(16, 170, 3)  # (B, N, C)
    h_prev = torch.randn(16, 170, 64)  # (B, N, hidden_dim)

    h_t = model(x_t, h_prev)

    print(f"Input x_t shape: {x_t.shape}")
    print(f"Input h_prev shape: {h_prev.shape}")
    print(f"Output h_t shape: {h_t.shape}")

    assert h_t.shape == (16, 170, 64), f"Expected (16, 170, 64), got {h_t.shape}"
    print("SpatialGRUCell test passed!")
