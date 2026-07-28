# BeamGuard

**Risk-Aware Multimodal Beam Forecasting and Adaptive Virtual Beamwidth Control for 6G mmWave V2I Links**

BeamGuard is a multimodal sensing-aided beam-management framework for
millimeter-wave vehicle-to-infrastructure links. It combines camera,
radar, LiDAR, GPS, and optional mmWave beam-power observations to
forecast future beam distributions and select risk-aware virtual
beamwidth actions.

Virtual beamwidth denotes adjacent-beam coverage in the codebook index
space. It does not denote physical analog wide-beam synthesis.

## Repository structure

- `beamguard/` — model, planner, calibration, data, and evaluation code
- `scripts/` — training, evaluation, preprocessing, standardization, and audit scripts
- `configs/` — experiment configurations
- `reproduce/` — reproduction entry points
- `docs/` — data preparation, split protocols, and reproducibility notes
- `manifest_templates/` — manifest schema and synthetic examples
- `reproducibility_evidence/` — compact derived result summaries

## Data availability

Raw DeepSense 6G measurements are not redistributed through this
repository. Download the required scenarios from the official
DeepSense 6G source and follow `docs/DATA_PREPARATION.md`.

The reported study uses Scenarios 32 and 33 for the main joint
day--night evaluation and Scenarios 31 and 34 for additional held-out
scenario tests.

## Installation

```bash
git clone https://github.com/AbidemiMatthew/BeamGuard.git
cd BeamGuard

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Main experimental settings

- Codebook size: `M = 64`
- History length: `H = 8`
- Prediction horizon: `T = 5`
- Training batch size: `2`
- Evaluation batch size: `1`
- Optimizer: AdamW
- Initial learning rate: `1e-4`
- Learning-rate schedule: cosine annealing with `T_max = 12`
- Main random seeds: `7, 13, 23, 37, 53`

## Reproduction

See:

- `docs/DATA_PREPARATION.md`
- `docs/SPLIT_PROTOCOLS.md`
- `docs/REPRODUCIBILITY.md`
- `reproduce/README.md`

## Citation

Citation metadata are provided in `CITATION.cff`.

## Licence

See `LICENSE`.
