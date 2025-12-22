"""
STAEGRU - Hybrid model combining STAEFormer's spatial attention
with GRU's temporal modeling for traffic flow prediction.

New architecture (fixed):
- SpatialGRU: Processes time steps sequentially with spatial attention + GRU
- Output projection: Maps final hidden state to predictions
- Proper causal processing (no future information leakage)
- h_{t-1} spatial features maintained through hidden state
"""
import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from hybrid_model.spatial_gru import SpatialGRU


class STAEGRU(nn.Module):
    """
    Fixed hybrid model combining STAEFormer's spatial feature extraction
    with GRU's temporal modeling.

    Architecture:
    1. SpatialGRU: Process time steps sequentially with spatial attention + GRU
       - For each time step t:
         a. Generate embedding with SingleStepEncoder
         b. Apply spatial attention to get S_t
         c. Project h_{t-1} and combine with S_t
         d. GRU update to get h_t
    2. Output projection: Map h_final to out_steps predictions

    Key improvements over original:
    - Proper causal processing (no future information leakage)
    - h_{t-1} spatial features maintained through hidden state projection
    - Similar to T-GCN's approach but with attention instead of GCN

    Args:
        num_nodes: Number of nodes in the graph
        in_steps: Number of input time steps
        out_steps: Number of output time steps to predict
        steps_per_day: Number of time steps per day (for time embeddings)
        input_dim: Input feature dimension
        input_embedding_dim: Input projection dimension
        tod_embedding_dim: Time-of-day embedding dimension
        dow_embedding_dim: Day-of-week embedding dimension
        spatial_embedding_dim: Node embedding dimension
        adaptive_embedding_dim: Adaptive embedding dimension
        feed_forward_dim: Feed-forward dimension in attention layers
        num_heads: Number of attention heads
        num_layers: Number of spatial attention layers
        dropout: Dropout rate
        gru_hidden_dim: GRU hidden state dimension
    """

    def __init__(
        self,
        num_nodes,
        in_steps=12,
        out_steps=12,
        steps_per_day=288,
        # STAEFormer embedding args
        input_dim=3,
        input_embedding_dim=24,
        tod_embedding_dim=24,
        dow_embedding_dim=24,
        spatial_embedding_dim=0,
        adaptive_embedding_dim=80,
        feed_forward_dim=256,
        num_heads=4,
        num_layers=3,
        dropout=0.1,
        # GRU args
        gru_hidden_dim=64,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.gru_hidden_dim = gru_hidden_dim

        # Model dimension (embedding output dimension)
        self.model_dim = (
            input_embedding_dim
            + tod_embedding_dim
            + dow_embedding_dim
            + spatial_embedding_dim
            + adaptive_embedding_dim
        )

        # SpatialGRU: Combines spatial attention with GRU
        self.spatial_gru = SpatialGRU(
            num_nodes=num_nodes,
            in_steps=in_steps,
            input_dim=input_dim,
            hidden_dim=gru_hidden_dim,
            model_dim=self.model_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            feed_forward_dim=feed_forward_dim,
            dropout=dropout,
            steps_per_day=steps_per_day,
        )

        # Output projection: hidden_dim -> out_steps
        self.output_proj = nn.Linear(gru_hidden_dim, out_steps)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: (batch_size, in_steps, num_nodes, input_dim+tod+dow)
               Shape: (B, T, N, C) where C=3 (traffic_flow, time_of_day, day_of_week)

        Returns:
            predictions: (batch_size, out_steps, num_nodes, 1)
        """
        batch_size = x.shape[0]

        # SpatialGRU processes time steps sequentially
        # Output: (B, N, hidden_dim) - final hidden state
        h_final = self.spatial_gru(x)

        # Output projection: each node generates out_steps predictions
        # (B, N, hidden_dim) -> (B, N, out_steps)
        predictions = self.output_proj(h_final)

        # Reshape to output format: (B, N, out_steps) -> (B, out_steps, N, 1)
        predictions = predictions.transpose(1, 2).unsqueeze(-1)

        return predictions

    @property
    def hyperparameters(self):
        return {
            "num_nodes": self.num_nodes,
            "in_steps": self.in_steps,
            "out_steps": self.out_steps,
            "gru_hidden_dim": self.gru_hidden_dim,
            "model_dim": self.model_dim,
        }


if __name__ == "__main__":
    # Test the hybrid model
    print("Testing STAEGRU...")
    model = STAEGRU(num_nodes=170, in_steps=12, out_steps=12)
    x = torch.randn(16, 12, 170, 3)  # (B, T, N, C)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (16, 12, 170, 1), f"Expected (16, 12, 170, 1), got {out.shape}"
    print("STAEGRU test passed!")
