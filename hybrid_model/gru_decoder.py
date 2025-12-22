"""
GRU Decoder - Decodes temporal features using GRU for multi-step prediction.
Processes each node independently to capture temporal dynamics.
"""
import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import from tmodel using absolute path
import importlib.util

# Load gru.py directly to avoid __init__.py import issues
gru_spec = importlib.util.spec_from_file_location("gru", os.path.join(parent_dir, "tmodel", "models", "gru.py"))
gru_module = importlib.util.module_from_spec(gru_spec)
gru_spec.loader.exec_module(gru_module)
GRUCell = gru_module.GRUCell
GRULinear = gru_module.GRULinear


class GRUDecoder(nn.Module):
    """
    Decodes temporal features using GRU for multi-step prediction.
    Processes each node independently to capture temporal dynamics.

    The input is reshaped from (B, T, N, C) to (B*N, T, C) to process
    each node's time series independently through the GRU.
    """

    def __init__(self, input_dim=176, hidden_dim=64, out_steps=12):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.out_steps = out_steps

        # Use existing GRU cell from tmodel
        self.gru_cell = GRUCell(input_dim, hidden_dim)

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

        # Initialize hidden state
        # GRUCell expects hidden_state with shape (batch_size, hidden_dim * num_features)
        # But our GRUCell is designed to work with num_nodes as the feature dimension
        # We need to adapt it for our use case where input_dim is the feature dimension

        # Reshape input to work with GRUCell's expected format
        # GRUCell expects (batch_size, num_nodes) where num_nodes is the input_dim
        # We'll treat each input feature as a "node"

        # Initialize hidden state with zeros
        hidden = torch.zeros(batch_size, input_dim * self.hidden_dim).type_as(x)

        # Process sequence
        outputs = []
        for t in range(seq_len):
            output, hidden = self.gru_cell(x[:, t, :], hidden)
            # output is (batch_size, input_dim * hidden_dim)
            # Reshape to (batch_size, input_dim, hidden_dim)
            output = output.reshape((batch_size, input_dim, self.hidden_dim))
            outputs.append(output)

        # Use last output's mean across input dimension
        last_output = outputs[-1]  # (B, input_dim, hidden_dim)
        last_hidden = last_output.mean(dim=1)  # (B, hidden_dim)

        # Predict all out_steps at once (prevents data leakage)
        predictions = self.output_proj(last_hidden)  # (B, out_steps)

        return predictions


if __name__ == "__main__":
    # Test the decoder
    model = GRUDecoder(input_dim=176, hidden_dim=64, out_steps=12)
    x = torch.randn(16 * 170, 12, 176)  # (B*N, T, C)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (16 * 170, 12), f"Expected {(16 * 170, 12)}, got {out.shape}"
    print("GRUDecoder test passed!")
