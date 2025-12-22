"""
GRU Decoder - Decodes temporal features using GRU for multi-step prediction.
Processes each node independently to capture temporal dynamics.
"""
import torch
import torch.nn as nn


class GRUDecoder(nn.Module):
    """
    Decodes temporal features using GRU for multi-step prediction.
    Processes each node independently to capture temporal dynamics.

    The input is reshaped from (B, T, N, C) to (B*N, T, C) to process
    each node's time series independently through the GRU.
    """

    def __init__(self, input_dim=152, hidden_dim=64, out_steps=12):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.out_steps = out_steps

        # Use PyTorch's optimized nn.GRU (vectorized, GPU-optimized)
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)

        # Output projection: map hidden state to multi-step predictions
        self.output_proj = nn.Linear(hidden_dim, out_steps)

    def forward(self, x):
        """
        Args:
            x: (batch_size * num_nodes, in_steps, input_dim)
        Returns:
            predictions: (batch_size * num_nodes, out_steps)
        """
        batch_size, seq_len, input_dim = x.shape

        # Process entire sequence at once (no loop - highly optimized)
        # output: (batch_size, seq_len, hidden_dim)
        output, hidden = self.gru(x)

        # Use last timestep's output for prediction
        last_hidden = output[:, -1, :]  # (batch_size, hidden_dim)

        # Predict all out_steps at once (prevents data leakage)
        predictions = self.output_proj(last_hidden)  # (batch_size, out_steps)

        return predictions


if __name__ == "__main__":
    # Test the decoder
    model = GRUDecoder(input_dim=152, hidden_dim=64, out_steps=12)
    x = torch.randn(16 * 170, 12, 152)  # (B*N, T, C)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (16 * 170, 12), f"Expected {(16 * 170, 12)}, got {out.shape}"
    print("GRUDecoder test passed!")
