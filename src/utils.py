from pathlib import Path
from PIL import Image, ImageDraw
import math

def create_contact_sheet(
    images_dir: Path,
    output_path: Path,
    columns: int = 5,
    cell_width: int = 320,
    cell_height: int = 220
):
    supported_formats = {".jpg", ".jpeg", ".png", ".bmp"}

    images = sorted(
        path for path in images_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_formats
    )

    rows = math.ceil(len(images) / columns)

    sheet = Image.new(
        "RGB",
        (columns * cell_width, rows * cell_height),
        color="white"
    )

    draw = ImageDraw.Draw(sheet)

    for index, image_path in enumerate(images):
        column = index % columns
        row = index // columns

        x = column * cell_width
        y = row * cell_height

        with Image.open(image_path) as image:
            image = image.convert("RGB")

            image.thumbnail(
                (cell_width - 10, cell_height - 30)
            )

            sheet.paste(image, (x + 5, y + 5))

        draw.text(
            (x + 5, y + cell_height - 20),
            str(index),
            fill="black"
        )
        output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sheet.save(output_path)

    for index, image_path in enumerate(images):
        print(f"{index}: {image_path.name}")

    print(f"Contact sheet saved: {output_path}")

def draw_bounding_boxes(
    image_path: Path,
    label_path: Path,
    classes: list[str],
    output_path: Path
):
    with Image.open(image_path) as source:
        image = source.convert("RGB")

    draw = ImageDraw.Draw(image)

    width, height = image.size

    lines = label_path.read_text(
        encoding="utf-8"
    ).splitlines()

    for line in lines:
        if not line.strip():
            continue

        class_id, x, y, w, h = line.split()

        class_id = int(class_id)
        x, y, w, h = map(float, (x, y, w, h))

        x_min = (x - w / 2) * width
        y_min = (y - h / 2) * height
        x_max = (x + w / 2) * width
        y_max = (y + h / 2) * height

        draw.rectangle(
            (x_min, y_min, x_max, y_max),
            outline="red",
            width=2
        )

        draw.text(
            (x_min, max(0, y_min - 12)),
            classes[class_id],
            fill="red"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    image.save(output_path)

if __name__ == "__main__":
    create_contact_sheet(
        images_dir=Path("test_data/traffic_v5_mini/images"),
        output_path=Path("data/raw/contact_sheet.jpg")
    )

