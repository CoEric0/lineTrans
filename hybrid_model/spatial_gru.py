"""
SpatialGRU - Wraps SpatialGRUCell to process temporal sequences.

Similar to TGCN, it processes time steps sequentially while maintaining
a hidden state that carries both spatial and temporal information.
"""
import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from hybrid_model.spatial_gru_cell import SpatialGRUCell


class SpatialGRU(nn.Module):
    """
    Process temporal sequences using SpatialGRUCell.

    Processes time steps sequentially, similar to TGCN:
    - h_0 = zeros
    - for t in range(T):
    -     h_t = SpatialGRUCell(x_t, h_{t-1})

    This ensures causal processing (no future information leakage)
    and proper spatial feature integration at each time step.

    Args:
        num_nodes: Number of nodes in the graph
        in_steps: Number of input time steps
        input_dim: Input feature dimension
        hidden_dim: GRU hidden state dimension
        model_dim: Embedding dimension
        num_heads: Number of attention heads
        num_layers: Number of spatial attention layers
        feed_forward_dim: Feed-forward dimension in attention layers
        dropout: Dropout rate
        steps_per_day: Number of time steps per day
    """

    def __init__(
        self,
        num_nodes,
        in_steps=12,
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
        self.in_steps = in_steps
        self.hidden_dim = hidden_dim
        self.model_dim = model_dim

        self.cell = SpatialGRUCell(
            num_nodes=num_nodes,
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            model_dim=model_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            feed_forward_dim=feed_forward_dim,
            dropout=dropout,
            steps_per_day=steps_per_day,
        )

    def forward(self, x):
        """
        Process temporal sequence.

        Args:
            x: (B, T, N, input_dim+2) - Input sequence

        Returns:
            h_final: (B, N, hidden_dim) - Final hidden state (after last time step)
        """
        B, T, N = x.shape[:3]

        # Initialize hidden state
        h = torch.zeros(B, N, self.hidden_dim, dtype=x.dtype, device=x.device)

        # Process each time step sequentially
        for t in range(T):
            x_t = x[:, t, :, :]  # (B, N, input_dim+2)
            h = self.cell(x_t, h)  # (B, N, hidden_dim)

        return h  # Return final hidden state

    @property
    def hyperparameters(self):
        return {
            "num_nodes": self.num_nodes,
            "in_steps": self.in_steps,
            "hidden_dim": self.hidden_dim,
            "model_dim": self.model_dim,
        }


if __name__ == "__main__":
    # Test the SpatialGRU
    print("Testing SpatialGRU...")
    model = SpatialGRU(
        num_nodes=170,
        in_steps=12,
        input_dim=3,
        hidden_dim=64,
        model_dim=152,
        num_heads=4,
        num_layers=3,
    )

    x = torch.randn(16, 12, 170, 3)  # (B, T, N, C)
    h_final = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {h_final.shape}")

    assert h_final.shape == (16, 170, 64), f"Expected (16, 170, 64), got {h_final.shape}"
    print("SpatialGRU test passed!")
