from pathlib import Path

from scripts.prepare_roboflow_dataset import (
    CANONICAL_CLASSES,
    class_remap,
    image_file_count,
    image_hashes,
)


def test_class_remap_merges_misspelled_goalkeeper() -> None:
    names = [
        "assistant_referee",
        "ball",
        "goalkeeper",
        "goolkeaper",
        "player",
        "referee",
    ]

    mapping = class_remap(names)

    assert mapping[2] == mapping[3] == CANONICAL_CLASSES.index("goalkeeper")
    assert set(mapping.values()) == set(range(len(CANONICAL_CLASSES)))


def test_image_hashes_distinguish_files_from_unique_content(tmp_path: Path) -> None:
    images = tmp_path / "train" / "images"
    images.mkdir(parents=True)
    (images / "first.jpg").write_bytes(b"same image")
    (images / "copy.jpg").write_bytes(b"same image")
    (images / "different.png").write_bytes(b"different image")

    assert image_file_count(tmp_path) == 3
    assert len(image_hashes(tmp_path)) == 2
