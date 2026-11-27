from pathlib import Path
import math

from PIL import Image

BOUNDARY_EPSILON = 1e-6

def validate_image(image_path: Path) -> list[str]:
    errors = []

    try:
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size

            if width <= 0 or height <= 0:
                errors.append("Invalid image dimensions")

    except Exception as error:
        errors.append(f"Cannot read image: {error}")

    return errors

def validate_label_file(label_path: Path, num_classes: int) -> list[str]:
    errors = []

    with label_path.open("r", encoding="utf-8") as file:
        lines = file.readlines()

    for line_number, line in enumerate(lines, start=1):
        values = line.strip().split()

        if not values:
            continue

        if len(values) != 5:
            errors.append(f"Line {line_number}: expected 5 values")
            continue

        try:
            class_id = int(values[0])
            x_center, y_center, width, height = map(float, values[1:])
        except ValueError:
            errors.append(f"Line {line_number}: invalid numeric values")
            continue

        if not 0 <= class_id < num_classes:
            errors.append(f"Line {line_number}: unknown class ID {class_id}")

        coordinates = [x_center, y_center, width, height]

        if not all(math.isfinite(value) for value in coordinates):
            errors.append(f"Line {line_number}: coordinates must be finite")
            continue

        if not all(0 <= value <= 1 for value in coordinates):
            errors.append(f"Line {line_number}: coordinates must be between 0 and 1")

        if width <= 0 or height <= 0:
            errors.append(f"Line {line_number}: width and height must be positive")

        x_min = x_center - width / 2
        x_max = x_center + width / 2

        y_min = y_center - height / 2
        y_max = y_center + height / 2

        if x_min < -BOUNDARY_EPSILON or x_max > 1 + BOUNDARY_EPSILON:
            errors.append(
                f"Line {line_number}: bounding box exceeds image width "
                f"(x_min={x_min:.10f}, x_max={x_max:.10f})"
            )

        if y_min < -BOUNDARY_EPSILON or y_max > 1 + BOUNDARY_EPSILON:
            errors.append(
                f"Line {line_number}: bounding box exceeds image height "
                f"(y_min={y_min:.10f}, y_max={y_max:.10f})"
            )

    return errors

def validate_dataset(
    images_dir: Path,
    labels_dir: Path,
    num_classes: int
) -> dict:
    supported_formats = {".jpg", ".jpeg", ".png", ".bmp"}

    results = {
        "valid_images": [],
        "invalid_images": [],
        "missing_labels": [],
        "invalid_labels": [],
        "unmatched_labels": []
    }

    images = {
        path.stem: path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in supported_formats
    }

    labels = {
        path.stem: path
        for path in labels_dir.glob("*.txt")
    }

    for image_name, image_path in images.items():
        image_errors = validate_image(image_path)

        if image_errors:
            results["invalid_images"].append({
                "file": image_name,
                "errors": image_errors
            })
            continue

        results["valid_images"].append(image_name)

        label_path = labels.get(image_name)

        if label_path is None:
            results["missing_labels"].append(image_name)
            continue

        label_errors = validate_label_file(label_path, num_classes)

        if label_errors:
            results["invalid_labels"].append({
                "file": image_name,
                "errors": label_errors
            })

    for label_name in labels:
        if label_name not in images:
            results["unmatched_labels"].append(label_name)

    return results