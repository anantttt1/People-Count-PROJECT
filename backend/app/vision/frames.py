"""Safe decoding of camera frames received from the browser.

Only baseline/progressive JPEG is accepted. Image dimensions are read from the JPEG header
*before* decoding so a tiny file that claims to be 50 000 x 50 000 pixels (a decompression
bomb) is rejected without allocating memory for it.

Three layers, because one parser bug must not be enough to exhaust memory:
1. a strict header parser (below) checks MAX_FRAME_DIMENSION before decoding;
2. OpenCV's own pixel ceiling (``OPENCV_IO_MAX_IMAGE_PIXELS``, set in ``backend/app/__init__``);
3. the decoded image must have exactly the size the header announced.
"""
from __future__ import annotations

import cv2
import numpy as np

# SOF markers carrying frame dimensions (excludes DHT C4, JPG C8, DAC CC)
_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
# Markers without a length field that never appear before the frame header of a valid file:
# 0x00 (stuffed byte), TEM, RST0-7, a second SOI, EOI.
_NOT_IN_HEADER = {0x00, 0x01, 0xD8, 0xD9, *range(0xD0, 0xD8)}


class FrameError(ValueError):
    pass


def jpeg_size(data: bytes) -> tuple[int, int]:
    """Return (width, height) from a JPEG header, or raise FrameError.

    The parser is strict on purpose: every byte between SOI and the frame header must belong
    to a well-formed marker segment. libjpeg skips stray bytes until it finds the next marker,
    so a lenient parser can be steered onto a fake SOF hidden inside another segment while
    libjpeg decodes the real, huge one. Browsers' canvas encoders never produce such files,
    so rejecting them costs nothing.
    """
    if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
        raise FrameError("frame is not a JPEG image")
    i = 2
    n = len(data)
    while i + 4 <= n:
        if data[i] != 0xFF:
            raise FrameError("corrupt JPEG header")
        marker = data[i + 1]
        if marker == 0xFF:  # fill byte before a marker
            i += 1
            continue
        if marker in _NOT_IN_HEADER:
            raise FrameError("corrupt JPEG header")
        length = (data[i + 2] << 8) | data[i + 3]
        if length < 2 or i + 2 + length > n:
            raise FrameError("corrupt JPEG segment")
        if marker in _SOF:
            if length < 8:
                raise FrameError("corrupt JPEG frame header")
            height = (data[i + 5] << 8) | data[i + 6]
            width = (data[i + 7] << 8) | data[i + 8]
            if width == 0 or height == 0:
                raise FrameError("JPEG has zero dimensions")
            return width, height
        if marker == 0xDA:  # start of scan before any SOF
            break
        i += 2 + length
    raise FrameError("JPEG dimensions not found")


def decode_jpeg(data: bytes, max_bytes: int, max_dimension: int) -> np.ndarray:
    if len(data) > max_bytes:
        raise FrameError(f"frame is {len(data)} bytes; limit is {max_bytes}")
    width, height = jpeg_size(data)
    if width > max_dimension or height > max_dimension:
        raise FrameError(f"frame is {width}x{height}; limit is {max_dimension}px per side")
    try:
        # IGNORE_ORIENTATION: decode exactly what the header describes (canvas JPEGs carry no EXIF).
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                             cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    except cv2.error as exc:  # e.g. OpenCV's pixel ceiling
        raise FrameError("JPEG could not be decoded") from exc
    if frame is None or frame.size == 0:
        raise FrameError("JPEG could not be decoded")
    if frame.shape[0] != height or frame.shape[1] != width:
        raise FrameError("JPEG header does not match the image data")
    return frame
