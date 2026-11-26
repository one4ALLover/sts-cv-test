from PIL import Image

from src.validate_labels import validate_dataset


def test_missing_label(tmp_path):
    images_dir = tmp_path / "images"
    labels_dir = tmp_path / "labels"

    images_dir.mkdir()
    labels_dir.mkdir()

    Image.new("RGB", (100, 100)).save(images_dir / "car_001.jpg")

    results = validate_dataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        num_classes=11
    )

    assert "car_001" in results["missing_labels"]