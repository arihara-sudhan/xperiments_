"""Dependency-free glory-lily vs sunflower classifier.

The classifier deliberately uses only pixel relationships.  It does not use
file names, directory names, metadata, a learned model, or an external API.
"""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


RGB = Tuple[int, int, int]
SUNFLOWER = "sunflower"
GLORY_LILY = "glory_lily"

# Kept as a named version so the frozen revision is unambiguous.
CLASSIFIER_VERSION = "3-normalized-warm-gold-v1"
GOLD_FRACTION_THRESHOLD = 0.30
CHROMA_THRESHOLD = 40


def _paeth(left: int, up: int, upper_left: int) -> int:
    estimate = left + up - upper_left
    left_distance = abs(estimate - left)
    up_distance = abs(estimate - up)
    upper_left_distance = abs(estimate - upper_left)
    if left_distance <= up_distance and left_distance <= upper_left_distance:
        return left
    if up_distance <= upper_left_distance:
        return up
    return upper_left


def _unfilter(row: List[int], previous: Sequence[int], filter_type: int, bytes_per_pixel: int) -> None:
    for index in range(len(row)):
        left = row[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
        up = previous[index]
        upper_left = previous[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
        if filter_type == 1:
            value = left
        elif filter_type == 2:
            value = up
        elif filter_type == 3:
            value = (left + up) // 2
        elif filter_type == 4:
            value = _paeth(left, up, upper_left)
        elif filter_type == 0:
            value = 0
        else:
            raise ValueError(f"Unsupported PNG filter: {filter_type}")
        row[index] = (row[index] + value) & 255


def decode_png_rgb(path: Path) -> List[List[RGB]]:
    """Decode the simple 8-bit RGB PNGs used by this project using stdlib only."""

    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")

    position = 8
    idat = bytearray()
    width = height = color_type = bit_depth = interlace = None
    while position < len(data):
        size = struct.unpack(">I", data[position : position + 4])[0]
        chunk_type = data[position + 4 : position + 8]
        chunk = data[position + 8 : position + 8 + size]
        position += size + 12
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _, interlace, _ = struct.unpack(">IIBBBBB", chunk)
        elif chunk_type == b"IDAT":
            idat.extend(chunk)
        elif chunk_type == b"IEND":
            break

    if (width, height, bit_depth, color_type, interlace) != (64, 64, 8, 2, 0):
        raise ValueError("Expected a non-interlaced 64x64, 8-bit RGB PNG")

    bytes_per_pixel = 3
    row_bytes = width * bytes_per_pixel
    raw = zlib.decompress(bytes(idat))
    expected_size = height * (row_bytes + 1)
    if len(raw) != expected_size:
        raise ValueError(f"Unexpected PNG payload size in {path}")

    rows: List[List[RGB]] = []
    previous = [0] * row_bytes
    offset = 0
    for _ in range(height):
        filter_type = raw[offset]
        offset += 1
        row = list(raw[offset : offset + row_bytes])
        offset += row_bytes
        _unfilter(row, previous, filter_type, bytes_per_pixel)
        rows.append([tuple(row[i : i + 3]) for i in range(0, row_bytes, 3)])  # type: ignore[list-item]
        previous = row
    return rows


def _is_warm_gold(pixel: RGB) -> bool:
    red, green, blue = pixel
    # Yellow/gold petal pixels are bright, warm, and substantially less blue.
    # The relationship is intentionally broad enough to include anti-aliasing.
    return red >= 180 and green >= 130 and blue <= 140 and red >= green + 5 and green >= blue + 25


def _is_chromatic(pixel: RGB) -> bool:
    return max(pixel) - min(pixel) >= CHROMA_THRESHOLD


def image_features(path: Path) -> dict[str, float | int]:
    pixels = [pixel for row in decode_png_rgb(path) for pixel in row]
    chromatic_pixels = sum(_is_chromatic(pixel) for pixel in pixels)
    warm_gold_pixels = sum(_is_warm_gold(pixel) for pixel in pixels)
    gold_fraction = warm_gold_pixels / chromatic_pixels if chromatic_pixels else 0.0
    return {
        "chromatic_pixels": chromatic_pixels,
        "warm_gold_pixels": warm_gold_pixels,
        "gold_fraction": gold_fraction,
    }


def classify(path: Path) -> str:
    features = image_features(path)
    if features["gold_fraction"] >= GOLD_FRACTION_THRESHOLD:
        return SUNFLOWER
    return GLORY_LILY


def _main(paths: Iterable[str]) -> None:
    for raw_path in paths:
        path = Path(raw_path)
        features = image_features(path)
        print(
            f"{path}: {classify(path)} "
            f"(gold={features['warm_gold_pixels']}, chromatic={features['chromatic_pixels']}, "
            f"fraction={features['gold_fraction']:.3f})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=str)
    _main(parser.parse_args().paths)
