from pathlib import Path

from src.prepare_dataset import split_dataset


def create_test_groups():
    return [
        [Path("image_1.jpg"), Path("image_2.jpg")],
        [Path("image_3.jpg"), Path("image_4.jpg")],
        [Path("image_5.jpg")],
        [Path("image_6.jpg")],
        [Path("image_7.jpg")],
        [Path("image_8.jpg")],
        [Path("image_9.jpg")],
        [Path("image_10.jpg")]
    ]

def test_all_images_preserved():
    groups = create_test_groups()
    splits = split_dataset(groups, seed=42)

    original = [
        image for group in groups
        for image in group
    ]

    result = [
        image for images in splits.values()
        for image in images
    ]

    assert sorted(original) == sorted(result)

def test_no_split_overlap():
    groups = create_test_groups()
    splits = split_dataset(groups, seed=42)

    train = set(splits["train"])
    val = set(splits["val"])
    test = set(splits["test"])

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)

def test_groups_not_separated():
    groups = create_test_groups()
    splits = split_dataset(groups, seed=42)

    for group in groups:
        assert any(
            set(group).issubset(images)
            for images in splits.values()
        )

def test_split_reproducibility():
    groups = create_test_groups()

    first = split_dataset(groups, seed=42)
    second = split_dataset(groups, seed=42)

    assert first == second