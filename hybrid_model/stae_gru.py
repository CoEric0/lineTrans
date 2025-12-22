"""
STAEGRU - Hybrid model combining STAEFormer's spatial feature extraction
with GRU's temporal modeling for traffic flow prediction.
"""
import torch
import torch.nn as nn
import sys
import os

# Handle both relative and absolute imports
try:
    from .stae_encoder import STAEFormerEncoder
    from .gru_decoder import GRUDecoder
except ImportError:
    # Running as script directly
    from stae_encoder import STAEFormerEncoder
    from gru_decoder import GRUDecoder


class STAEGRU(nn.Module):
    """
    Hybrid model combining STAEFormer's spatial feature extraction
    with GRU's temporal modeling for traffic flow prediction.

    Architecture:
    - STAEFormer Encoder: Extract spatial features from input
    - Reshape: (B, T, N, C) -> (B*N, T, C) for GRU processing
    - GRU Decoder: Process temporal dynamics for each node independently
    - Reshape: (B*N, out_steps) -> (B, out_steps, N, 1) for output
    """

    def __init__(
        self,
        num_nodes,
        in_steps=12,
        out_steps=12,
        steps_per_day=288,
        # STAEFormer encoder args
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
        # GRU decoder args
        gru_hidden_dim=64,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.model_dim = (
            input_embedding_dim
            + tod_embedding_dim
            + dow_embedding_dim
            + spatial_embedding_dim
            + adaptive_embedding_dim
        )

        # STAEFormer encoder
        self.encoder = STAEFormerEncoder(
            num_nodes=num_nodes,
            in_steps=in_steps,
            steps_per_day=steps_per_day,
            input_dim=input_dim,
            input_embedding_dim=input_embedding_dim,
            tod_embedding_dim=tod_embedding_dim,
            dow_embedding_dim=dow_embedding_dim,
            spatial_embedding_dim=spatial_embedding_dim,
            adaptive_embedding_dim=adaptive_embedding_dim,
            feed_forward_dim=feed_forward_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
        )

        # GRU decoder
        self.decoder = GRUDecoder(
            input_dim=self.model_dim,
            hidden_dim=gru_hidden_dim,
            out_steps=out_steps,
        )

    def forward(self, x):
        """
        Args:
            x: (batch_size, in_steps, num_nodes, input_dim+tod+dow)
               Shape: (B, T, N, C) where C=3 (traffic_flow, time_of_day, day_of_week)
        Returns:
            predictions: (batch_size, out_steps, num_nodes, 1)
        """
        batch_size = x.shape[0]

        # Extract spatial features using STAEFormer encoder
        features = self.encoder(x)  # (B, T, N, model_dim)

        # Reshape for GRU: (B, T, N, model_dim) -> (B*N, T, model_dim)
        # Use contiguous() and view() for better performance
        features = features.transpose(1, 2).contiguous()  # (B, N, T, model_dim)
        features = features.view(
            batch_size * self.num_nodes, self.in_steps, self.model_dim
        )

        # Temporal modeling with GRU
        predictions = self.decoder(features)  # (B*N, out_steps)

        # Reshape back: (B*N, out_steps) -> (B, out_steps, N, 1)
        # Combine into single view operation for better performance
        predictions = predictions.view(batch_size, self.num_nodes, self.out_steps)
        predictions = predictions.transpose(1, 2).unsqueeze(-1)  # (B, out_steps, N, 1)

        return predictions


if __name__ == "__main__":
    # Test the hybrid model
    model = STAEGRU(num_nodes=170, in_steps=12, out_steps=12)
    x = torch.randn(16, 12, 170, 3)  # (B, T, N, C)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (16, 12, 170, 1), f"Expected (16, 12, 170, 1), got {out.shape}"
    print("STAEGRU test passed!")
