"""Smart Vision AI - real-time people counter backend."""
import os as _os

# Second, independent limit on decoded image size, enforced inside OpenCV's own decoders (it is
# read on the first decode, so it must be set before any frame is decoded). vision/frames.py
# already checks the configured MAX_FRAME_DIMENSION from the JPEG header; this ceiling still holds
# if a crafted file ever makes that header parser and libjpeg disagree. 4096 x 4096 is the largest
# value MAX_FRAME_DIMENSION accepts.
_os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(4096 * 4096))

__version__ = "1.0.0"
