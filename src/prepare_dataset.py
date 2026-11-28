import argparse
import hashlib
import json
import random
import shutil

from collections import Counter
from pathlib import Path

from src.utils import draw_bounding_boxes
from src.validate_labels import validate_dataset

def create_manifest(output_dir: Path):
    lines = []

    files = sorted(
        path for path in output_dir.rglob("*")
        if path.is_file()
        and path.name != ".gitkeep"
    )

    for path in files:
        checksum = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        relative_path = path.relative_to(output_dir)

        lines.append(
            f"{checksum}  {relative_path.as_posix()}"
        )

    manifest_path = Path("reports/manifest.sha256")

    manifest_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

def create_dataset_report(
    splits: dict[str, list[Path]],
    labels_dir: Path,
    classes: list[str],
    seed: int,
    best_score: float
):
    lines = [
        "# Dataset report",
        "",
        "## Dataset preparation",
        "",
        "- All 40 original images were manually reviewed.",
        "- Missing and incorrect annotations were corrected using CVAT.",
        "- Corrected annotations passed automated validation.",
        "- Original dataset was preserved.",
        "- Related images were grouped before splitting.",
        f"- Random seed: {seed}",
        f"- Split score: {best_score}",
        "",
        "## Dataset split",
        "",
        "| Split | Images | Objects |",
        "|---|---:|---:|"
    ]

    statistics = {}

    for split_name, images in splits.items():
        counts = count_classes(images, labels_dir)
        statistics[split_name] = counts

        lines.append(
            f"| {split_name} | {len(images)} | "
            f"{sum(counts.values())} |"
        )

    lines.extend([
        "",
        "## Original dataset issues",
        "",
        "- Missing annotation files: 10.",
        "- Invalid bounding boxes: 4.",
        "- Unknown class ID occurrences: 2.",
        "- Corrupted images: 0.",
        "",
        "## Splitting methodology",
        "",
        "Related frames were grouped to reduce the risk of data leakage.",
        "Groups were assigned to train, validation and test subsets.",
        "The algorithm evaluated up to 1000 candidate splits.",
        "Class coverage and target proportions of 70/15/15 "
        "were used as selection criteria.",
        "",
        "## Limitations",
        "",
        "- The dataset contains only 40 images.",
        "- Class distribution is imbalanced.",
        "- The lorry class is absent from the test subset.",
        "- The distinction between truck and lorry is not "
        "explicitly defined in the provided class list.",
        "- Evaluation metrics may be unstable due to "
        "the small dataset size.",
        "- The dataset is intended for demonstrating "
        "the experimental pipeline."
    ])

    lines.extend([
        "",
        "## Class distribution",
        "",
        "| Class | Train | Val | Test |",
        "|---|---:|---:|---:|"
    ])

    for class_id, class_name in enumerate(classes):
        lines.append(
            f"| {class_name} | "
            f"{statistics['train'][class_id]} | "
            f"{statistics['val'][class_id]} | "
            f"{statistics['test'][class_id]} |"
        )

    report_path = Path("reports/dataset_report.md")

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare and validate YOLO dataset"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("test_data/traffic_v5_mini"),
        help="Path to the original dataset"
    )

    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("test_data/traffic_v5_corrected/labels"),
        help="Path to the corrected annotations"
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed"),
        help="Path to the processed dataset"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset splitting"
    )

    parser.add_argument(
        "--groups",
        type=Path,
        default=Path("configs/dataset_groups.json"),
        help="Path to dataset groups configuration"
    )

    return parser.parse_args()

def build_groups(
    images: list[Path],
    groups_path: Path
) -> list[list[Path]]:

    config = json.loads(
        groups_path.read_text(encoding="utf-8")
    )

    image_map = {
        image.name: image
        for image in images
    }

    groups = []
    assigned = set()

    for group_name, filenames in config.items():
        group = []

        for filename in filenames:
            if filename not in image_map:
                raise ValueError(
                    f"Unknown image in group {group_name}: {filename}"
                )

            if filename in assigned:
                raise ValueError(
                    f"Image assigned multiple times: {filename}"
                )

            group.append(image_map[filename])
            assigned.add(filename)

        if group:
            groups.append(group)

    for image in images:
        if image.name not in assigned:
            groups.append([image])

    return groups

def split_dataset(
    groups: list[list[Path]],
    seed: int = 42
) -> dict[str, list[Path]]:

    groups = groups.copy()

    rng = random.Random(seed)
    rng.shuffle(groups)

    total_images = sum(len(group) for group in groups)

    targets = {
        "train": total_images * 0.70,
        "val": total_images * 0.15,
        "test": total_images * 0.15
    }

    splits = {
        "train": [],
        "val": [],
        "test": []
    }

    for group in groups:
        split_name = max(
            targets,
            key=lambda name: targets[name] - len(splits[name])
        )

        splits[split_name].extend(group)

    return splits

def count_classes(
    images: list[Path],
    labels_dir: Path
) -> Counter:

    counts = Counter()

    for image in images:
        label_path = labels_dir / f"{image.stem}.txt"

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        for line in lines:
            if not line.strip():
                continue

            class_id = int(line.split()[0])

            counts[class_id] += 1

    return counts

def build_class_cache(
    images: list[Path],
    labels_dir: Path
) -> dict[Path, Counter]:

    return {
        image: count_classes([image], labels_dir)
        for image in images
    }

def evaluate_split(
    splits: dict[str, list[Path]],
    class_cache: dict[Path, Counter],
    num_classes: int
) -> float:

    total_images = sum(
        len(images) for images in splits.values()
    )

    ratios = {
        "train": 0.70,
        "val": 0.15,
        "test": 0.15
    }

    score = 0

    for split_name, images in splits.items():
        counts = Counter()

        for image in images:
            counts.update(class_cache[image])

        for class_id in range(num_classes):
            if counts[class_id] == 0:
                if split_name == "train":
                    score += 1000
                else:
                    score += 100

        target = total_images * ratios[split_name]

        score += abs(len(images) - target)

    return score

def find_best_split(
    groups: list[list[Path]],
    class_cache: dict[Path, Counter],
    num_classes: int,
    seed: int = 42,
    attempts: int = 1000
) -> tuple[dict[str, list[Path]], float]:

    best_splits = None
    best_score = float("inf")

    for attempt in range(attempts):

        splits = split_dataset(
            groups,
            seed + attempt
        )

        score = evaluate_split(
            splits,
            class_cache,
            num_classes
        )

        if score < best_score:
            best_score = score
            best_splits = splits

        if best_score == 0:
            break

    return best_splits, best_score

def save_dataset(
    splits: dict[str, list[Path]],
    labels_dir: Path,
    output_dir: Path
):
    for directory in ("images", "labels"):
        path = output_dir / directory

        if path.exists():
            shutil.rmtree(path)
    
    for split_name, images in splits.items():

        output_images = output_dir / "images" / split_name
        output_labels = output_dir / "labels" / split_name

        output_images.mkdir(parents=True, exist_ok=True)
        output_labels.mkdir(parents=True, exist_ok=True)

        for image in images:
            label = labels_dir / f"{image.stem}.txt"

            shutil.copy2(image, output_images / image.name)
            shutil.copy2(label, output_labels / label.name)

def create_dataset_yaml(
    output_dir: Path,
    classes: list[str]
):
    lines = [
        "train: images/train",
        "val: images/val",
        "test: images/test",
        f"nc: {len(classes)}",
        "names:"
    ]

    for class_id, class_name in enumerate(classes):
        lines.append(f"  {class_id}: {class_name}")

    yaml_path = output_dir / "dataset.yaml"

    yaml_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

def main():
    args = parse_args()

    dataset_dir = args.input
    images_dir = dataset_dir / "images"
    labels_dir = args.labels
    classes_path = dataset_dir / "classes.txt"

    # Защита исходных данных от удаления
    output_dir = args.output.resolve()
    samples_dir = Path("reports/samples").resolve()

    for destination in (output_dir, samples_dir):
        for source in (dataset_dir.resolve(), labels_dir.resolve()):
            if (
                destination.is_relative_to(source)
                or source.is_relative_to(destination)
            ):
                raise SystemExit(
                    "Output directory overlaps source dataset"
                )

    if (
        output_dir.is_relative_to(samples_dir)
        or samples_dir.is_relative_to(output_dir)
    ):
        raise SystemExit("Output directories overlap")

    # Загрузка классов
    classes = classes_path.read_text(
        encoding="utf-8"
    ).splitlines()

    num_classes = len(classes)

    # Валидация датасета
    results = validate_dataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        num_classes=num_classes
    )

    for key in (
        "invalid_images",
        "invalid_labels",
        "missing_labels",
        "unmatched_labels"
    ):
        if results[key]:
            print(f"{key}: {results[key]}")

    if any(results[key] for key in (
        "invalid_images",
        "invalid_labels",
        "missing_labels",
        "unmatched_labels"
    )):
        raise SystemExit("Dataset validation failed")

    print("Dataset validation passed")

    # Получение изображений
    supported_formats = {".jpg", ".jpeg", ".png", ".bmp"}

    images = sorted(
        path for path in images_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_formats
    )

    # Группировка и разделение датасета
    groups = build_groups(images, args.groups)
    class_cache = build_class_cache(images, labels_dir)

    splits, best_score = find_best_split(
        groups,
        class_cache,
        num_classes,
        seed=args.seed
    )

    # Сохранение датасета
    save_dataset(splits, labels_dir, args.output)
    create_dataset_yaml(args.output, classes)

    # Обновление визуализаций
    for split_name in splits:
        sample_dir = samples_dir / split_name

        if sample_dir.exists():
            shutil.rmtree(sample_dir)

    for split_name, split_images in splits.items():
        for image in split_images[:3]:
            draw_bounding_boxes(
                image_path=image,
                label_path=labels_dir / f"{image.stem}.txt",
                classes=classes,
                output_path=samples_dir
                / split_name / image.name
            )

    # Формирование отчёта и контрольных сумм
    create_dataset_report(
        splits,
        labels_dir,
        classes,
        args.seed,
        best_score
    )

    create_manifest(args.output)

    files = sorted(
        path for path in output_dir.rglob("*")
        if path.is_file()
        and path.name != ".gitkeep"
        and path.suffix != ".cache"
    )

    # Итоговая информация
    print(f"Total images: {len(images)}")
    print(f"Total groups: {len(groups)}")

    for split_name, split_images in splits.items():
        print(f"{split_name}: {len(split_images)} images")

    print(f"Best split score: {best_score}")
    print(f"Dataset saved to: {args.output}")
    print("Dataset preparation completed successfully")


if __name__ == "__main__":
    main()