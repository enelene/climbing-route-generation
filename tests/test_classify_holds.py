import numpy as np

from climbing_route_gen.perception.classify_holds import crop_with_padding


def test_crop_with_padding_basic_shape():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    crop = crop_with_padding(image, bbox_xyxy=(100, 50, 150, 100), pad_frac=0.0)
    assert crop.shape == (50, 50, 3)


def test_crop_with_padding_adds_margin():
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    crop = crop_with_padding(image, bbox_xyxy=(100, 50, 150, 100), pad_frac=0.2)
    # 50x50 box, 20% padding -> +-10px each side -> 70x70
    assert crop.shape == (70, 70, 3)


def test_crop_with_padding_clips_to_image_bounds():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    # Box flush with the bottom-right corner: padding on that side must clip
    # at the image edge (100) instead of reading out of bounds, while the
    # top-left side still gets its full padding (90-5=85).
    crop = crop_with_padding(image, bbox_xyxy=(90, 90, 100, 100), pad_frac=0.5)
    assert crop.shape[:2] == (15, 15)


def test_crop_with_padding_full_image_box():
    image = np.zeros((50, 60, 3), dtype=np.uint8)
    crop = crop_with_padding(image, bbox_xyxy=(0, 0, 60, 50), pad_frac=0.1)
    assert crop.shape == (50, 60, 3)
