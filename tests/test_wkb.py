"""WKB point decoding, checked against bytes built by hand with `struct`."""

import struct

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
from ts4d.io._wkb import points_to_array


def wkb_point(x, y, z=None, big_endian=False):
    """Build the WKB bytes of one point from first principles."""
    e = ">" if big_endian else "<"
    flag = 0 if big_endian else 1
    if z is None:
        return struct.pack(f"{e}BIdd", flag, 1, x, y)
    return struct.pack(f"{e}BIddd", flag, 1001, x, y, z)


@pytest.fixture
def xy(rng):
    return rng.uniform(-180, 180, 500), rng.uniform(-90, 90, 500)


def test_2d_points(xy):
    x, y = xy
    arr = pa.array([wkb_point(a, b) for a, b in zip(x, y)], type=pa.binary())
    out = points_to_array(arr)
    assert out.shape == (500, 2)
    assert np.array_equal(out[:, 0], x) and np.array_equal(out[:, 1], y)


def test_3d_points(xy, rng):
    x, y = xy
    z = rng.uniform(0, 500, 500)
    arr = pa.array([wkb_point(a, b, c) for a, b, c in zip(x, y, z)], pa.binary())
    out = points_to_array(arr)
    assert out.shape == (500, 3) and np.array_equal(out[:, 2], z)


def test_big_endian(xy):
    x, y = xy
    arr = pa.array([wkb_point(a, b, big_endian=True) for a, b in zip(x, y)],
                   type=pa.binary())
    assert np.array_equal(points_to_array(arr)[:, 0], x)


def test_chunked_array(xy):
    x, y = xy
    blobs = [wkb_point(a, b) for a, b in zip(x, y)]
    chunked = pa.chunked_array([pa.array(blobs[:200], pa.binary()),
                                pa.array(blobs[200:], pa.binary())])
    out = points_to_array(chunked)
    assert np.array_equal(out[:, 0], x) and np.array_equal(out[:, 1], y)


def test_sliced_array_respects_offset(xy):
    """A sliced Arrow array shares buffers with its parent; the offset matters."""
    x, y = xy
    arr = pa.array([wkb_point(a, b) for a, b in zip(x, y)], type=pa.binary())
    out = points_to_array(arr.slice(100, 50))
    assert np.array_equal(out[:, 0], x[100:150])


def test_large_binary_type(xy):
    x, y = xy
    arr = pa.array([wkb_point(a, b) for a, b in zip(x, y)], type=pa.large_binary())
    assert np.array_equal(points_to_array(arr)[:, 1], y)


def test_empty():
    assert points_to_array(pa.array([], type=pa.binary())).shape == (0, 2)


def test_mixed_byte_order_rejected():
    arr = pa.array([wkb_point(1, 2), wkb_point(3, 4, big_endian=True)], pa.binary())
    with pytest.raises(ValueError, match="byte order"):
        points_to_array(arr)


def test_non_point_records_rejected():
    arr = pa.array([wkb_point(1, 2), wkb_point(1, 2, 3)], pa.binary())  # 21 vs 29
    with pytest.raises(ValueError, match="uniform WKB points"):
        points_to_array(arr)
