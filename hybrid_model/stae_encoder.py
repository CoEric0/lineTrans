"""
STAEFormer Encoder - Extract spatial features using STAEFormer's embedding and attention layers.
Returns (B, T, N, model_dim=176) without output projection.
"""
import torch
import torch.nn as nn
import sys
import os

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from smodel.STAEformer import SelfAttentionLayer

class STAEFormerEncoder(nn.Module):
    """
    Extracts spatial features using STAEFormer's embedding and attention layers.
    Returns (B, T, N, model_dim) without output projection.
    """

    def __init__(
        self,
        num_nodes,
        in_steps=12,
        steps_per_day=288,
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
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.steps_per_day = steps_per_day
        self.input_dim = input_dim
        self.input_embedding_dim = input_embedding_dim
        self.tod_embedding_dim = tod_embedding_dim
        self.dow_embedding_dim = dow_embedding_dim
        self.spatial_embedding_dim = spatial_embedding_dim
        self.adaptive_embedding_dim = adaptive_embedding_dim
        self.model_dim = (
            input_embedding_dim
            + tod_embedding_dim
            + dow_embedding_dim
            + spatial_embedding_dim
            + adaptive_embedding_dim
        )
        self.num_heads = num_heads
        self.num_layers = num_layers

        # Embedding layers
        self.input_proj = nn.Linear(input_dim, input_embedding_dim)
        if tod_embedding_dim > 0:
            self.tod_embedding = nn.Embedding(steps_per_day, tod_embedding_dim)
        if dow_embedding_dim > 0:
            self.dow_embedding = nn.Embedding(7, dow_embedding_dim)
        if spatial_embedding_dim > 0:
            self.node_emb = nn.Parameter(
                torch.empty(num_nodes, spatial_embedding_dim)
            )
            nn.init.xavier_uniform_(self.node_emb)
        if adaptive_embedding_dim > 0:
            self.adaptive_embedding = nn.init.xavier_uniform_(
                nn.Parameter(torch.empty(in_steps, num_nodes, adaptive_embedding_dim))
            )

        # Attention layers
        self.attn_layers_t = nn.ModuleList(
            [
                SelfAttentionLayer(self.model_dim, feed_forward_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )

        self.attn_layers_s = nn.ModuleList(
            [
                SelfAttentionLayer(self.model_dim, feed_forward_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(self, x):
        """
        Args:
            x: (batch_size, in_steps, num_nodes, input_dim+tod+dow)
        Returns:
            features: (batch_size, in_steps, num_nodes, model_dim)
        """
        batch_size = x.shape[0]

        # Extract time features
        if self.tod_embedding_dim > 0:
            tod = x[..., 1]
        if self.dow_embedding_dim > 0:
            dow = x[..., 2]
        x = x[..., : self.input_dim]

        # Input projection
        x = self.input_proj(x)  # (B, T, N, input_embedding_dim)
        features = [x]

        # Add embeddings
        if self.tod_embedding_dim > 0:
            tod_emb = self.tod_embedding(
                (tod * self.steps_per_day).long()
            )  # (B, T, N, tod_embedding_dim)
            features.append(tod_emb)
        if self.dow_embedding_dim > 0:
            dow_emb = self.dow_embedding(
                dow.long()
            )  # (B, T, N, dow_embedding_dim)
            features.append(dow_emb)
        if self.spatial_embedding_dim > 0:
            spatial_emb = self.node_emb.expand(
                batch_size, self.in_steps, *self.node_emb.shape
            )
            features.append(spatial_emb)
        if self.adaptive_embedding_dim > 0:
            adp_emb = self.adaptive_embedding.expand(
                size=(batch_size, *self.adaptive_embedding.shape)
            )
            features.append(adp_emb)

        x = torch.cat(features, dim=-1)  # (B, T, N, model_dim)

        # # Temporal attention (along time dimension)
        # for attn in self.attn_layers_t:
        #     x = attn(x, dim=1)

        # Spatial attention (along node dimension)
        for attn in self.attn_layers_s:
            x = attn(x, dim=2)

        # Return features without output projection
        return x  # (B, T, N, model_dim)


if __name__ == "__main__":
    # Test the encoder
    model = STAEFormerEncoder(num_nodes=170)
    x = torch.randn(16, 12, 170, 3)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (16, 12, 170, 176), f"Expected (16, 12, 170, 176), got {out.shape}"
    print("STAEFormerEncoder test passed!")


class SingleStepEncoder(nn.Module):
    """
    Generate embeddings for a single time step without spatial attention.
    Spatial attention will be applied separately in SpatialGRUCell per time step.

    This ensures no cross-time information leakage and allows proper
    integration with GRU-style hidden state propagation.

    Args:
        num_nodes: Number of nodes in the graph
        in_steps: Number of input time steps (for adaptive embedding)
        steps_per_day: Number of time steps per day (for time-of-day embedding)
        input_dim: Input feature dimension
        input_embedding_dim: Input projection dimension
        tod_embedding_dim: Time-of-day embedding dimension
        dow_embedding_dim: Day-of-week embedding dimension
        spatial_embedding_dim: Node embedding dimension
        adaptive_embedding_dim: Adaptive embedding dimension
    """

    def __init__(
        self,
        num_nodes,
        in_steps=12,
        steps_per_day=288,
        input_dim=3,
        input_embedding_dim=24,
        tod_embedding_dim=24,
        dow_embedding_dim=24,
        spatial_embedding_dim=0,
        adaptive_embedding_dim=80,
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.steps_per_day = steps_per_day
        self.input_dim = input_dim
        self.input_embedding_dim = input_embedding_dim
        self.tod_embedding_dim = tod_embedding_dim
        self.dow_embedding_dim = dow_embedding_dim
        self.spatial_embedding_dim = spatial_embedding_dim
        self.adaptive_embedding_dim = adaptive_embedding_dim
        self.model_dim = (
            input_embedding_dim
            + tod_embedding_dim
            + dow_embedding_dim
            + spatial_embedding_dim
            + adaptive_embedding_dim
        )

        # Embedding layers
        self.input_proj = nn.Linear(input_dim, input_embedding_dim)
        if tod_embedding_dim > 0:
            self.tod_embedding = nn.Embedding(steps_per_day, tod_embedding_dim)
        if dow_embedding_dim > 0:
            self.dow_embedding = nn.Embedding(7, dow_embedding_dim)
        if spatial_embedding_dim > 0:
            self.node_emb = nn.Parameter(
                torch.empty(num_nodes, spatial_embedding_dim)
            )
            nn.init.xavier_uniform_(self.node_emb)
        if adaptive_embedding_dim > 0:
            self.adaptive_embedding = nn.init.xavier_uniform_(
                nn.Parameter(torch.empty(in_steps, num_nodes, adaptive_embedding_dim))
            )

    def forward(self, x, t_idx=None):
        """
        Generate embedding for a single time step.

        Args:
            x: (batch_size, num_nodes, input_dim+tod+dow) for single time step
            t_idx: Optional time step index for adaptive embedding.
                   If None, uses t=0 (or first dim of batch processing)

        Returns:
            embedding: (batch_size, num_nodes, model_dim)
        """
        batch_size = x.shape[0]

        # Extract time features first (before modifying x)
        tod = None
        dow = None
        if self.tod_embedding_dim > 0:
            tod = x[..., 1]
        if self.dow_embedding_dim > 0:
            dow = x[..., 2]

        # Extract and project input features
        x_input = x[..., : self.input_dim]
        x = self.input_proj(x_input)  # (B, N, input_embedding_dim)
        features = [x]

        # Add time-of-day embedding
        if self.tod_embedding_dim > 0 and tod is not None:
            tod_emb = self.tod_embedding(
                (tod * self.steps_per_day).long()
            )  # (B, N, tod_embedding_dim)
            features.append(tod_emb)

        # Add day-of-week embedding
        if self.dow_embedding_dim > 0 and dow is not None:
            dow_emb = self.dow_embedding(
                dow.long()
            )  # (B, N, dow_embedding_dim)
            features.append(dow_emb)

        # Add spatial embedding
        if self.spatial_embedding_dim > 0:
            spatial_emb = self.node_emb.expand(
                batch_size, *self.node_emb.shape
            )  # (B, N, spatial_embedding_dim)
            features.append(spatial_emb)

        # Add adaptive embedding
        if self.adaptive_embedding_dim > 0:
            if t_idx is not None:
                adp_emb = self.adaptive_embedding[t_idx].expand(
                    batch_size, *self.adaptive_embedding.shape[1:]
                )  # (B, N, adaptive_embedding_dim)
            else:
                adp_emb = self.adaptive_embedding[0].expand(
                    batch_size, *self.adaptive_embedding.shape[1:]
                )  # (B, N, adaptive_embedding_dim)
            features.append(adp_emb)

        x = torch.cat(features, dim=-1)  # (B, N, model_dim)

        return x


if __name__ == "__main__":
    # Test the single-step encoder
    model = SingleStepEncoder(num_nodes=170)
    x = torch.randn(16, 170, 3)  # (B, N, C) - single time step
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    assert out.shape == (16, 170, 152), f"Expected (16, 170, 152), got {out.shape}"
    print("SingleStepEncoder test passed!")
