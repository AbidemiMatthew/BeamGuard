# Reproducibility

## Environment

- Exact package versions: `requirements-lock.txt`
- Installation requirements: `requirements.txt`
- Python version: `python-version.txt`
- Primary framework: PyTorch
- Reported platform: Apple M2 Pro with 16-GB unified memory and MPS

## Main model settings

- Codebook size: `M = 64`
- History length: `H = 8`
- Prediction horizon: `T = 5`
- Embedding dimension: `d = 256`
- Attention heads: `4`
- Fusion layers: `2`
- History layers: `2`
- Decoder layers: `2`
- Feed-forward dimension: `1024`
- Dropout: `0.1`

## Training settings

- Optimizer: AdamW
- Initial learning rate: `1e-4`
- Weight decay: `1e-4`
- Schedule: cosine annealing
- Scheduler horizon: `T_max = 12`
- Maximum epochs: `12`
- Early-stopping patience: `4`
- Training batch size: `2`
- Evaluation batch size: `1`
- Gradient accumulation: none

Batch size 2 is the common optimization setting used in all reported
learned-model experiments. A one-epoch feasibility audit confirmed that
batch size 4 is also executable, but it was not used to replace or
reinterpret the completed experimental campaign.
