from pathlib import Path
from pprint import pprint

from src.validate_labels import validate_dataset


def main():
    dataset_dir = Path("test_data/traffic_v5_mini")

    images_dir = dataset_dir / "images"
    labels_dir = Path(
    "test_data/traffic_v5_corrected/labels"
    )
    
    classes_path = dataset_dir / "classes.txt"

    classes = classes_path.read_text(
        encoding="utf-8"
    ).splitlines()

    num_classes = len(classes)

    results = validate_dataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        num_classes=num_classes
    )

    pprint(results)


if __name__ == "__main__":
    main()