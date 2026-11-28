import argparse
from pathlib import Path

import yaml
from ultralytics import YOLO

from datetime import datetime
import hashlib
import subprocess
import json

from ultralytics import settings
from src.tensorboard_logger import TensorBoardLogger

from ultralytics.data.utils import check_det_dataset

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run YOLO detection experiment"
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/yolo.yaml"),
        help="Path to experiment configuration"
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/processed/dataset.yaml"),
        help="Path to dataset configuration"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration without training"
    )

    return parser.parse_args()

def load_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)

def validate_config(config: dict):
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary")

    required_fields = [
        "model", "epochs", "imgsz", "batch",
        "device", "seed", "project", "name"
    ]

    for field in required_fields:
        if field not in config:
            raise ValueError(f"Missing configuration field: {field}")

    for field in ("epochs", "imgsz", "batch"):
        if type(config[field]) is not int or config[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")    

def create_run_dir(config: dict) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    run_dir = Path(config["project"]) / (
        f"{config['name']}_{timestamp}"
    )

    run_dir.mkdir(parents=True, exist_ok=False)

    return run_dir

def get_git_version() -> dict:
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True
    ).strip()

    status = subprocess.check_output(
        ["git", "status", "--porcelain"],
        text=True
    ).strip()

    return {
        "commit": commit,
        "dirty": bool(status)
    }

def get_dataset_version() -> str:
    manifest = Path("reports/manifest.sha256")

    return hashlib.sha256(
        manifest.read_bytes()
    ).hexdigest()

def save_run_metadata(
    run_dir: Path,
    config: dict,
    data_path: Path,
    dry_run: bool
):
    metadata = {
        "config": config,
        "dataset": data_path.as_posix(),
        "dataset_version": get_dataset_version(),
        "code_version": get_git_version(),
        "dry_run": dry_run
    }

    with (run_dir / "metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

def verify_dataset_manifest(dataset_dir: Path):
    manifest = Path("reports/manifest.sha256")

    expected_files = set()

    with manifest.open("r", encoding="utf-8") as file:
        for line in file:
            expected_hash, relative_path = line.strip().split("  ", 1)

            expected_files.add(relative_path)

            file_path = dataset_dir / relative_path

            if not file_path.is_file():
                raise ValueError(f"Missing dataset file: {file_path}")

            actual_hash = hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest()

            if actual_hash != expected_hash:
                raise ValueError(f"Checksum mismatch: {file_path}")

    actual_files = {
        path.relative_to(dataset_dir).as_posix()
        for path in dataset_dir.rglob("*")
        if path.is_file()
        and path.name != ".gitkeep"
        and path.suffix != ".cache"
    }

    extra_files = actual_files - expected_files

    if extra_files:
        raise ValueError(f"Unexpected dataset files: {extra_files}")

    print("Dataset integrity verified.")
def validate_dataset_config(data_path: Path):
    dataset = check_det_dataset(
        str(data_path.resolve()),
        autodownload=False
    )

    for split in ("train", "val", "test"):
        split_path = dataset.get(split)

        if not split_path:
            raise ValueError(f"Missing dataset split: {split}")

        if not Path(split_path).is_dir():
            raise ValueError(f"Invalid split directory: {split_path}")

    print("Dataset configuration verified.")

def main():
    args = parse_args()

    config = load_config(args.config)
    validate_config(config)

    if not args.data.is_file():
        raise SystemExit("Dataset configuration not found")

    verify_dataset_manifest(args.data.parent)
    validate_dataset_config(args.data)

    run_dir = create_run_dir(config)

    save_run_metadata(
        run_dir,
        config,
        args.data,
        args.dry_run
    )

    print("Experiment configuration:")

    for key, value in config.items():
        print(f"  {key}: {value}")

    print(f"Dataset: {args.data}")
    print(f"Run directory: {run_dir}")

    logger = TensorBoardLogger(run_dir)

    try:
        logger.log_config(config)

        if args.dry_run:
            print("Dry-run completed. Training skipped.")
            return

        model_name = config.pop("model")

        config["project"] = str(run_dir.parent.resolve())
        config["name"] = run_dir.name
        config["exist_ok"] = True

        settings.update({"tensorboard": False})

        model = YOLO(model_name)

        model.add_callback(
            "on_fit_epoch_end",
            logger.on_fit_epoch_end
        )

        model.train(
            data=str(args.data.resolve()),
            **config
        )

    finally:
        logger.close()

if __name__ == "__main__":
    main()