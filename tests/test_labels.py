from pathlib import Path

from src.validate_labels import validate_label_file

def test_valid_label():
    label_path = Path("test_label.txt")
    label_path.write_text(
        "1 0.5 0.5 0.2 0.4\n",
        encoding="utf-8"
    )

    errors = validate_label_file(label_path, num_classes=11)

    assert errors == []

    label_path.unlink()


def test_unknown_class():
    label_path = Path("test_label.txt")
    label_path.write_text(
        "11 0.5 0.5 0.2 0.4\n",
        encoding="utf-8"
    )

    errors = validate_label_file(label_path, num_classes=11)

    assert any("unknown class ID 11" in error for error in errors)

    label_path.unlink()

def test_bounding_box_exceeds_image():
    label_path = Path("test_label.txt")
    label_path.write_text(
        "1 0.1 0.5 0.4 0.4\n",
        encoding="utf-8"
    )

    errors = validate_label_file(label_path, num_classes=11)

    assert any(
        "bounding box exceeds image width" in error
        for error in errors
    )

    label_path.unlink()

def test_negative_height():
    label_path = Path("test_label.txt")
    label_path.write_text(
        "1 0.5 0.5 0.4 -0.2\n",
        encoding="utf-8"
    )

    errors = validate_label_file(label_path, num_classes=11)

    assert any(
        "width and height must be positive" in error
        for error in errors
    )

    label_path.unlink()

def test_nan_coordinate():
    label_path = Path("test_label.txt")
    label_path.write_text(
        "1 nan 0.5 0.2 0.4\n",
        encoding="utf-8"
    )

    errors = validate_label_file(label_path, num_classes=11)

    assert any(
        "coordinates must be finite" in error
        for error in errors
    )

    label_path.unlink()

def test_infinite_coordinate():
    label_path = Path("test_label.txt")
    label_path.write_text(
        "1 inf 0.5 0.2 0.4\n",
        encoding="utf-8"
    )

    errors = validate_label_file(label_path, num_classes=11)

    assert any(
        "coordinates must be finite" in error
        for error in errors
    )

    label_path.unlink()

def test_bbox_within_boundary_epsilon(tmp_path):
    label_path = tmp_path / "label.txt"

    label_path.write_text(
        "1 0.983325 0.5 0.033351 0.2",
        encoding="utf-8"
    )

    errors = validate_label_file(label_path, 11)

    assert errors == []

def test_bbox_outside_boundary_epsilon(tmp_path):
    label_path = tmp_path / "label.txt"

    label_path.write_text(
        "1 0.983325 0.5 0.04 0.2",
        encoding="utf-8"
    )

    errors = validate_label_file(label_path, 11)

    assert any(
        "bounding box exceeds image width" in error
        for error in errors
    )