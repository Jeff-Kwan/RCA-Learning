"""Row-selectable 28×28 byte images and typed pixel reads."""

import numpy as np

from ..plugins import Argument, Definition, PrimitivePlugin, TypeDefinition
from ..representation import Value

SIDE = 28
IMAGE = "image28.uint8"
PIXEL = "pixel.uint8"
COORDINATE = "image28.coordinate"
PIXEL_READ = "image28.pixel"
RECTANGLE = "image28.rectangle"
RECT_SUM = "image28.rectangle_sum"


def image_rows(values):
    if not isinstance(values, np.ndarray) or values.dtype != np.uint8 or values.shape[1:] != (SIDE, SIDE):
        raise ValueError("Expected a row array of 28×28 uint8 images")
    return len(values)


def pixel_rows(values):
    if not isinstance(values, np.ndarray) or values.dtype != np.uint8 or values.ndim != 1:
        raise ValueError("Expected a row vector of uint8 intensities")
    return len(values)


def select_rows(values, rows):
    return values[np.asarray(rows, dtype=np.intp)]


def coordinates():
    for row in range(SIDE):
        for column in range(SIDE):
            yield Value(COORDINATE, (row, column))


def directed_coordinates():
    # Keep the first read available for tasks whose only signal is at that coordinate.
    yield Value(COORDINATE, (0, 0))
    for index in np.random.default_rng(59).permutation(np.arange(1, SIDE * SIDE)):
        yield Value(COORDINATE, divmod(int(index), SIDE))


def _coordinate(value):
    return (isinstance(value, tuple) and len(value) == 2
            and all(type(index) is int and 0 <= index < SIDE for index in value))


def _pixel(invocation):
    return pixel_values(invocation.argument(0).values, invocation.argument(1).value)


def pixel_values(images, coordinate):
    row, column = coordinate
    return images[:, row, column]


def directed_rectangles():
    rng = np.random.default_rng(59)
    while True:
        height, width = map(int, rng.integers(1, 11, size=2))
        row, column = map(int, rng.integers((0, 0), (SIDE - height + 1, SIDE - width + 1)))
        yield Value(RECTANGLE, (row, column, row + height, column + width))


def rectangle_values(images, bounds):
    top, left, bottom, right = bounds
    return images[:, top:bottom, left:right].sum(axis=(1, 2), dtype=np.int32)


def _rectangle(bounds):
    return (isinstance(bounds, tuple) and len(bounds) == 4 and all(type(i) is int for i in bounds)
            and 0 <= bounds[0] < bounds[2] <= SIDE and 0 <= bounds[1] < bounds[3] <= SIDE)


def _rectangle_rows(values):
    if not isinstance(values, np.ndarray) or values.dtype != np.int32 or values.ndim != 1:
        raise ValueError("Expected a row vector of rectangle sums")
    return len(values)


def _rectangle_sum(invocation):
    return rectangle_values(invocation.argument(0).values, invocation.argument(1).value)


image = PrimitivePlugin("image28", types=(
    TypeDefinition(IMAGE, lambda value: False, tuple, image_rows, select_rows, concatenate=np.concatenate),
    TypeDefinition(PIXEL, lambda value: type(value) is int and 0 <= value < 256, int,
                   pixel_rows, select_rows, lambda value, size: np.full(size, value, dtype=np.uint8),
                   concatenate=np.concatenate),
    TypeDefinition(COORDINATE, _coordinate, tuple, len),
), definitions=(
    Definition(PIXEL_READ, (Argument(IMAGE), Argument(COORDINATE, "parameter")), PIXEL,
               execute=_pixel, row_local=True,
               enumerate_arguments=lambda index, known, kind: coordinates() if index == 1 else ()),
))

rectangles = PrimitivePlugin("image28.rectangles", types=(
    TypeDefinition(RECTANGLE, _rectangle, tuple, len),
    TypeDefinition(RECT_SUM, lambda value: type(value) is int and 0 <= value <= SIDE * SIDE * 255,
                   int, _rectangle_rows, select_rows,
                   lambda value, size: np.full(size, value, dtype=np.int32), concatenate=np.concatenate),
), definitions=(
    Definition(RECT_SUM, (Argument(IMAGE), Argument(RECTANGLE, "parameter")), RECT_SUM,
               execute=_rectangle_sum, row_local=True),
))
