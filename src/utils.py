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

if __name__ == "__main__":
    create_contact_sheet(
        images_dir=Path("test_data/traffic_v5_mini/images"),
        output_path=Path("data/raw/contact_sheet.jpg")
    )