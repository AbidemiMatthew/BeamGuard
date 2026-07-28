from __future__ import annotations

import ast
import platform
import re
import subprocess
from pathlib import Path

import torch
import yaml


PROJECT = Path(".").resolve()
OUTDIR = Path(
    "/path/to/BeamGuard_cache/results/reproducibility_audit"
)
OUTDIR.mkdir(parents=True, exist_ok=True)
REPORT = OUTDIR / "architecture_training_reproducibility_audit.txt"

SOURCE_FILES = [
    Path("beamguard/baselines/predictor_baselines.py"),
    Path("beamguard/models/predictor.py"),
    Path("beamguard/models/encoders.py"),
    Path("beamguard/models/fusion.py"),
]

TRAINING_FILES = [
    Path("beamguard/train/train_predictor.py"),
    Path("scripts/train_predictor.py"),
    Path("scripts/run_suite.py"),
]

CONFIG = Path("configs/s32s33_t7_ablation_base.yaml")


def dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        left = dotted_name(node.value)
        return f"{left}.{node.attr}" if left else node.attr
    return ""


def function_signature(node: ast.FunctionDef) -> str:
    args = []

    positional = list(node.args.args)
    defaults = [None] * (len(positional) - len(node.args.defaults))
    defaults += list(node.args.defaults)

    for arg, default in zip(positional, defaults):
        if arg.arg == "self":
            continue
        if default is None:
            args.append(arg.arg)
        else:
            args.append(f"{arg.arg}={ast.unparse(default)}")

    return ", ".join(args)


LAYER_NAMES = {
    "Linear",
    "Conv1d",
    "Conv2d",
    "GRU",
    "LSTM",
    "Dropout",
    "BatchNorm1d",
    "BatchNorm2d",
    "LayerNorm",
    "MaxPool1d",
    "MaxPool2d",
    "AdaptiveAvgPool1d",
    "AdaptiveAvgPool2d",
    "MultiheadAttention",
    "TransformerEncoderLayer",
    "TransformerDecoderLayer",
}


def architecture_report(path: Path) -> list[str]:
    if not path.exists():
        return [f"MISSING SOURCE FILE: {path}"]

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    lines = [f"\nFILE: {path}"]

    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue

        init_node = next(
            (
                child
                for child in node.body
                if isinstance(child, ast.FunctionDef)
                and child.name == "__init__"
            ),
            None,
        )

        if init_node is None:
            continue

        lines.append(
            f"\nCLASS: {node.name}"
            f"({function_signature(init_node)})"
        )

        found = []

        for child in ast.walk(init_node):
            if not isinstance(child, ast.Call):
                continue

            call_name = dotted_name(child.func)
            leaf_name = call_name.split(".")[-1]

            if leaf_name not in LAYER_NAMES:
                continue

            source_segment = ast.get_source_segment(source, child)
            if source_segment is None:
                source_segment = ast.unparse(child)

            found.append(
                (
                    getattr(child, "lineno", -1),
                    source_segment.replace("\n", " "),
                )
            )

        if not found:
            lines.append("  No supported layer constructors found.")
        else:
            for lineno, text in sorted(found):
                lines.append(f"  L{lineno}: {text}")

    return lines


def recursive_config_items(obj, prefix=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            yield path, value
            yield from recursive_config_items(value, path)
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            path = f"{prefix}[{index}]"
            yield from recursive_config_items(value, path)


SCHEDULER_PATTERN = re.compile(
    r"lr_scheduler|scheduler|warmup|StepLR|MultiStepLR|"
    r"CosineAnnealing|ReduceLROnPlateau|OneCycleLR|"
    r"LambdaLR|ExponentialLR|scheduler\.step",
    re.IGNORECASE,
)

TRAINING_PATTERN = re.compile(
    r"learning_rate|(^|_)lr($|_)|batch_size|"
    r"gradient_accum|accumulation|weight_decay|"
    r"max_epochs|epochs|patience|optimizer",
    re.IGNORECASE,
)


report_lines = []

report_lines.append("=" * 78)
report_lines.append("BEAMGUARD REPRODUCIBILITY AUDIT")
report_lines.append("=" * 78)

report_lines.append("\nSYSTEM")
report_lines.append(f"Project: {PROJECT}")
report_lines.append(f"Python platform: {platform.platform()}")
report_lines.append(f"PyTorch: {torch.__version__}")
report_lines.append(
    f"MPS available: {torch.backends.mps.is_available()}"
)

try:
    hardware = subprocess.run(
        ["system_profiler", "SPHardwareDataType"],
        check=False,
        text=True,
        capture_output=True,
    ).stdout
    report_lines.append("\nMAC HARDWARE")
    report_lines.append(hardware.strip())
except Exception as error:
    report_lines.append(f"Hardware query failed: {error}")

report_lines.append("\n" + "=" * 78)
report_lines.append("ARCHITECTURE CONSTRUCTORS")
report_lines.append("=" * 78)

for source_file in SOURCE_FILES:
    report_lines.extend(architecture_report(source_file))

report_lines.append("\n" + "=" * 78)
report_lines.append("CONFIGURATION TRAINING SETTINGS")
report_lines.append("=" * 78)

if CONFIG.exists():
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    for path, value in recursive_config_items(cfg):
        if TRAINING_PATTERN.search(path):
            report_lines.append(f"{path}: {value}")
else:
    report_lines.append(f"MISSING CONFIG: {CONFIG}")

report_lines.append("\n" + "=" * 78)
report_lines.append("LEARNING-RATE SCHEDULER SEARCH")
report_lines.append("=" * 78)

scheduler_hits = []

for path in TRAINING_FILES:
    if not path.exists():
        continue

    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if SCHEDULER_PATTERN.search(line):
            scheduler_hits.append(
                f"{path}:{lineno}: {line.strip()}"
            )

if scheduler_hits:
    report_lines.extend(scheduler_hits)
else:
    report_lines.append(
        "No scheduler/warm-up/decay references found in the "
        "searched training files."
    )

report_lines.append("\n" + "=" * 78)
report_lines.append("BATCHING / OPTIMIZER SOURCE SEARCH")
report_lines.append("=" * 78)

training_hits = []

for path in TRAINING_FILES:
    if not path.exists():
        continue

    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if TRAINING_PATTERN.search(line):
            training_hits.append(
                f"{path}:{lineno}: {line.strip()}"
            )

report_lines.extend(
    training_hits
    if training_hits
    else ["No matching training lines found."]
)

REPORT.write_text(
    "\n".join(report_lines) + "\n",
    encoding="utf-8",
)

print("\n".join(report_lines))
print("\nSaved audit report:")
print(REPORT)
