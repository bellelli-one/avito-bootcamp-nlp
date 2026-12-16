"""Run ruRoBERTa-large or Qwen3.5-9B from a project checkout."""

import argparse
import hashlib
import os
import subprocess
import sys
import venv
import zipfile
from pathlib import Path
from typing import NamedTuple

from price.io import ROOT
from price.resources import MANIFEST, data_dir, sha, v5_weights, verify_adapter


class Run(NamedTuple):
    python: str | Path
    data: Path
    output: Path


def execute(python, *args):
    subprocess.run([str(python), *map(str, args)], cwd=ROOT, check=True)


def train_adapter(python, stage, folder, base):
    dest = ROOT / "weights" / "qwen" / stage
    if all((dest / f).is_file() for f in ("adapter_model.safetensors", "adapter_config.json")):
        print(f"Using completed stage {stage}: {dest}", flush=True)
        return
    if dest.exists():
        raise ValueError(f"Incomplete training stage. Move {dest} aside and retry.")
    execute(python, "-m", "price.heavy.train", stage, "--data", folder, *base)


def runtime(model, current):
    if current:
        return sys.executable
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Run with Python 3.12 (Windows: py -3.12 run.py ...).")
    name = "qwen" if model == "heavy" else "light"
    requirements = ROOT / "requirements" / f"{model}.txt"
    torch = next(s for s in requirements.read_text().splitlines() if s.startswith("torch=="))
    env = ROOT / f".venv-{name}"
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    stamp = env / ".installed"
    version = hashlib.sha256(requirements.read_bytes() + sys.version.encode()).hexdigest()
    if not python.is_file():
        print(f"Creating {env.name} ...", flush=True)
        venv.create(env, with_pip=True)
    if not stamp.exists() or stamp.read_text() != version:
        print("Installing GPU dependencies. The first run downloads several GB.", flush=True)
        execute(
            python,
            "-m",
            "pip",
            "install",
            torch,
            "--index-url",
            "https://download.pytorch.org/whl/cu126",
        )
        execute(python, "-m", "pip", "install", "-r", requirements)
        execute(python, "-m", "pip", "check")
        stamp.write_text(version)
    return python


def predict(python, model, folder, output, base, weights, validation):
    split = "val" if validation else "test"
    source = folder / (split + ".csv")
    dest = output / ("val.csv" if validation else "answer.csv")
    if dest.resolve() == source.resolve():
        raise ValueError("Keep the input CSVs outside the output directory.")
    args = ["-m", "price", model, "--input", source, "--output", dest, *base]
    if weights:
        args += ["--weights", weights]
    if validation and model == "heavy":
        args.append("--validation")
    execute(python, *args)
    if validation:
        execute(python, "-m", "price.score", source, dest)
    elif sha(source) == MANIFEST["data"]["test.csv"]:
        if sha(dest) == MANIFEST["answers"][model]:
            print("SHA-256 matches the Stepik submission.", flush=True)
        else:
            print(
                "WARNING: CSV passed format checks, but differs from the original submission.",
                flush=True,
            )
    print("Output:", dest, flush=True)


def run(model, args):
    heavy = model == "heavy"
    label = "qwen" if heavy else "v5"
    output = ROOT / "runs" / (label + "-retrained" if args.train else label)
    base = ["--base", args.base.resolve()] if args.base else []
    print(f"\n== {label} ==", flush=True)
    training = args.train
    weights = None
    if heavy and not training:
        verify_adapter("train" if args.val else "final")
    names = ["val.csv" if args.val else "test.csv"]
    if training:
        names = sorted(set(names + ["train.csv"] + (["val.csv", "test.csv"] if heavy else [])))
    folder = data_dir(names, args.data).resolve()
    python = runtime(model, args.current_env)
    execute(
        python,
        "-c",
        "import torch,sys; "
        "sys.exit('CUDA GPU with BF16 required. Run python run.py check for CPU verification.') "
        "if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() else "
        "print('GPU:',torch.cuda.get_device_name(0))",
    )
    if not heavy:
        weights = ROOT / "weights" / "light" if training else v5_weights(args.v5_zip)
    if training and heavy:
        weights = ROOT / "weights" / "qwen"
        print("Training Qwen on train, then evaluating on val.", flush=True)
        train_adapter(python, "train", folder, base)
        predict(python, model, folder, output, base, weights / "train", True)
        if args.val:
            return Run(python, folder, output)
        train_adapter(python, "final", folder, base)
        weights = weights / "final"
    if training and not heavy:
        print("Building missing v5 folds locally. This may take several hours.", flush=True)
        execute(python, "-m", "price.light.train", "--data", folder, "--output", weights, *base)
    predict(python, model, folder, output, base, weights, args.val)
    return Run(python, folder, output)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "python run.py ruroberta    -> runs/v5/answer.csv\n"
            "python run.py qwen         -> runs/qwen/answer.csv"
        ),
    )
    parser.add_argument(
        "task",
        nargs="?",
        default="qwen",
        choices=["ruroberta", "qwen", "check", "v5", "both"],
        help="ruroberta (alias v5), qwen (default), check (CPU validation replay), or both",
    )
    parser.add_argument("--data", type=Path, help="Original ZIP or folder with input CSVs")
    parser.add_argument("--val", action="store_true", help="Infer and score val instead of test")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train local weights instead of using the released models",
    )
    parser.add_argument("--v5-zip", type=Path, help="Use a local v5 ZIP instead of Google Drive")
    parser.add_argument("--base", type=Path, help="Local base model directory for a single model")
    parser.add_argument(
        "--current-env",
        action="store_true",
        help="Use a preconfigured Python environment without installing anything",
    )
    args = parser.parse_args()
    if args.task == "ruroberta":
        args.task = "v5"
    if args.task == "check":
        if args.train or args.val or args.base or args.v5_zip:
            parser.error("check only needs optional --data.")
        from price.review import check

        check(data_dir(["val.csv"], args.data) / "val.csv")
        return
    if args.task == "both" and (args.base or args.current_env):
        parser.error("Use --base and --current-env with one model at a time.")
    if args.v5_zip and (args.task == "qwen" or args.train):
        parser.error("--v5-zip requires ruroberta, v5 or both without --train.")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if not args.current_env:
        os.environ.pop("PYTHONPATH", None)
        os.environ["PYTHONNOUSERSITE"] = "1"
    if args.task in ("both", "qwen"):
        qwen = run("heavy", args)
    if args.task in ("both", "v5"):
        v5 = run("light", args)
    if args.task == "both" and args.val:
        execute(
            qwen.python,
            "-m",
            "price.compare",
            qwen.data / "val.csv",
            v5.output / "val.csv",
            qwen.output / "val.csv",
        )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"Step failed (exit {e.returncode}). See the error above.")
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as e:
        sys.exit(f"Error: {e}")
