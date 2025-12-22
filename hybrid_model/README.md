# STAEGRU Hybrid Model

This is a hybrid traffic flow prediction model that combines:
- **STAEFormer's spatial feature extraction** (embedding + spatial attention)
- **PyTorch's optimized GRU** for temporal modeling
- **Multi-step prediction** (12 steps ahead)

## Architecture

```
Input (B, T=12, N, 3) -> STAEFormer Encoder -> (B, 12, N, 152)
                                                    |
                                          Reshape to (B*N, 12, 152)
                                                    |
                                              GRU Decoder -> (B*N, 12)
                                                    |
                                          Reshape to (B, 12, N, 1)
```

## Performance

The optimized model uses PyTorch's native `nn.GRU` instead of a custom for-loop implementation:
- **Before optimization**: 4+ minutes per epoch
- **After optimization**: ~1-1.5 minutes per epoch (similar to original STAEFormer)

## Files

- `stae_encoder.py` - STAEFormer encoder (extract spatial features)
- `gru_decoder.py` - GRU decoder (temporal modeling, optimized with nn.GRU)
- `stae_gru.py` - Main hybrid model (optimized tensor operations)
- `config.yaml` - Configuration for all PEMS datasets
- `train_hybrid.py` - Training script
- `README.md` - This file

## Usage

### Training

```bash
# From the project root directory
cd hybrid_model
uv run python train_hybrid.py -d pems08 -g 0
```

Or from anywhere:
```bash
uv run python hybrid_model/train_hybrid.py -d pems08 -g 0
```

### Available Datasets

- PEMS03, PEMS04, PEMS07, PEMS08
- PEMSBAY, METRLA

## Model Parameters

- **Encoder output dimension**: 152 (24+24+24+0+80)
- **Default GRU hidden dimension**: 64
- **Total parameters**: ~1.24M

## Quick Test

```bash
uv run python -c "
import torch
from hybrid_model import STAEGRU

def make_test_data(b, t, n):
    traffic = torch.randn(b, t, n, 1)
    tod = torch.rand(b, t, n, 1) * 0.999
    dow = torch.rand(b, t, n, 1) * 0.999
    return torch.cat([traffic, tod, dow], dim=-1)

model = STAEGRU(num_nodes=170)
x = make_test_data(4, 12, 170)
out = model(x)
print(f'Input: {x.shape}, Output: {out.shape}')
assert out.shape == (4, 12, 170, 1)
print('Test passed!')
"
```
