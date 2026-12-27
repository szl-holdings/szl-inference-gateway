"""Exercise the private worker's still-image policy without loading a model."""
import base64
import io

import pytest
from PIL import Image

from szl_inference_gateway.cosmos_worker import decode_image

# Valid 2x2 PNG with an acTL declaring one frame and an fcTL before IDAT.
# Pillow's single-frame writer drops the animation chunks, so keep the bytes.
ONE_FRAME_APNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAACGFjVEwAAAABAAAAALQt6aAAAAAa"
    "ZmNUTAAAAAAAAAACAAAAAgAAAAAAAAAAAAEACgAA6FTcAAAAABZJREFUeJxjZGD4z8DAwMTAwMDA"
    "wAAACx8BA5iFl34AAAAASUVORK5CYII="
)


def picture(fmt="PNG", size=(2, 2), **options):
    stream = io.BytesIO()
    Image.new("RGB", size, "blue").save(stream, format=fmt, **options)
    return stream.getvalue()


def test_single_frame_apng_is_not_a_still_png():
    with Image.open(io.BytesIO(ONE_FRAME_APNG)) as image:
        assert image.n_frames == 1
        assert image.get_format_mimetype() == "image/apng"
        image.load()
    with pytest.raises(ValueError, match="still image"):
        decode_image(ONE_FRAME_APNG)


def test_multiple_frames_are_rejected():
    second = Image.new("RGB", (2, 2), "red")
    with pytest.raises(ValueError, match="still image"):
        decode_image(picture(save_all=True, append_images=[second]))


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_still_image_at_limits(fmt):
    with decode_image(picture(fmt, (4096, 1024))) as image:
        assert image.size == (4096, 1024)
        assert image.mode == "RGB"


@pytest.mark.parametrize("size", [(4097, 1), (1, 4097), (2048, 2049)])
def test_oversized_image_is_rejected(size):
    with pytest.raises(ValueError, match="dimensions"):
        decode_image(picture(size=size))
