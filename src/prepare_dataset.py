from pathlib import Path
from pprint import pprint

from src.validate_labels import validate_dataset

import argparse
import json
import random

from collections import Counter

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

def main():
    args = parse_args()

    dataset_dir = args.input

    images_dir = dataset_dir / "images"
    labels_dir = args.labels
    classes_path = dataset_dir / "classes.txt"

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

    pprint(results)

    # Остановка при обнаружении ошибок
    if any(results[key] for key in (
        "invalid_images",
        "invalid_labels",
        "missing_labels",
        "unmatched_labels"
    )):
        raise SystemExit("Dataset validation failed")

    # Получение списка изображений
    supported_formats = {".jpg", ".jpeg", ".png", ".bmp"}

    images = sorted(
        path for path in images_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_formats
    )

    # Формирование групп изображений
    groups = build_groups(images, args.groups)

    print(f"Total images: {len(images)}")
    print(f"Total groups: {len(groups)}")

    for index, group in enumerate(groups):
        print(f"Group {index}: {len(group)} images")

    # Создание кэша статистики классов
    class_cache = build_class_cache(
        images,
        labels_dir
    )

    # Поиск лучшего разделения
    splits, best_score = find_best_split(
        groups,
        class_cache,
        num_classes,
        seed=args.seed
    )

    # Вывод распределения изображений
    print("\nDataset split:")

    for split_name, split_images in splits.items():
        print(f"\n{split_name}: {len(split_images)} images")

        for image in split_images:
            print(f"  {image.name}")

    # Вывод распределения классов
    print("\nClass distribution:")

    for split_name, split_images in splits.items():
        counts = count_classes(split_images, labels_dir)

        print(f"\n{split_name.upper()}:")

        for class_id, class_name in enumerate(classes):
            print(f"  {class_name}: {counts[class_id]}")

    # Подсчёт представленности классов в группах
    class_groups = Counter()

    for group in groups:
        counts = count_classes(group, labels_dir)

        for class_id in counts:
            class_groups[class_id] += 1

    print("\nClass presence across groups:")

    for class_id, class_name in enumerate(classes):
        print(f"  {class_name}: {class_groups[class_id]} groups")

    # Вывод оценки лучшего разделения
    print(f"\nBest split score: {best_score}")


if __name__ == "__main__":
    main()