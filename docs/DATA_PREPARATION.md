# Data Preparation

BeamGuard uses the DeepSense 6G dataset. Raw dataset files are not
redistributed through this repository.

The reported experiments use Scenarios 31, 32, 33, and 34.

Use the preprocessing and standardization scripts under `scripts/` to
convert raw DeepSense files into the indexed representation expected by
BeamGuard.

Example:

```bash
python scripts/standardize_raw_deepsense_s32s33.py   --raw_root /path/to/raw_deepsense   --out_root /path/to/BeamGuard_cache/standardized   --manifest_csv /path/to/BeamGuard_cache/metadata/manifest_s32s33.csv   --scenarios 32 33
```

Audit each generated manifest:

```bash
python scripts/audit_manifest.py   --manifest /path/to/manifest.csv   --root /path/to/BeamGuard_cache/standardized
```

The audit should report zero missing files and zero continuity
violations. Do not commit raw measurements, standardized arrays, or
trained checkpoints.
