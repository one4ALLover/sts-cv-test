
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json


def main():
    source_dir = Path("test_data/traffic_v5_mini")
    output_path = Path("data/raw/traffic_cvat.zip")

    images_dir = source_dir / "images"
    labels_dir = source_dir / "labels"

    classes = (source_dir / "classes.txt").read_text(
        encoding="utf-8"
    ).splitlines()

    classes.append("unknown_review")

    supported_formats = {".jpg", ".jpeg", ".png", ".bmp"}

    images = sorted(
        path for path in images_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_formats
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    image_paths = []

    with ZipFile(output_path, "w", compression=ZIP_DEFLATED) as zip_file:

        for image_path in images:
            archive_image_path = f"images/train/{image_path.name}"

            zip_file.write(image_path, archive_image_path)

            image_paths.append(archive_image_path)

            label_path = labels_dir / f"{image_path.stem}.txt"

            archive_label_path = f"labels/train/{image_path.stem}.txt"

            if label_path.exists():
                zip_file.write(label_path, archive_label_path)
            else:
                zip_file.writestr(archive_label_path, "")

        zip_file.writestr(
            "train.txt",
            "\n".join(image_paths) + "\n"
        )

        config = {
            "path": ".",
            "train": "train.txt",
            "names": classes
        }

        zip_file.writestr(
            "data.yaml",
            json.dumps(config, ensure_ascii=False, indent=2)
        )

    print(f"Archive created: {output_path}")
    print(f"Images: {len(images)}")
    print(f"Classes: {len(classes)}")


if __name__ == "__main__":
    main()
