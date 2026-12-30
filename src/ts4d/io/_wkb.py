"""Decode WKB point geometry straight out of Arrow buffers.

A WKB point is a fixed-size record:

    byte 0      endianness (0 = big, 1 = little)
    bytes 1-4   geometry type (uint32): 1 = Point, 1001 = PointZ,
                or 0x20000000-flagged variants (ISO / EWKB with SRID)
    bytes 5-12  X (float64)
    bytes 13-20 Y (float64)
    bytes 21-28 Z (float64, PointZ only)

So a column of 2D points is just an (n, 21) byte matrix, and the
coordinates are a strided view into it.  No geometry library needed.
"""

import numpy as np
import pyarrow as pa

_SIZE = {21: 2, 29: 3}  # record length -> number of coordinates


def _decode_chunk(chunk):
    """One pyarrow BinaryArray of points -> (n, 2|3) float64."""
    n = len(chunk)
    if n == 0:
        return np.empty((0, 2))

    _, off_buf, val_buf = chunk.buffers()
    off_dtype = np.int64 if pa.types.is_large_binary(chunk.type) else np.int32
    offs = np.frombuffer(off_buf, dtype=off_dtype)[chunk.offset : chunk.offset + n + 1]
    lengths = np.diff(offs)

    size = int(lengths[0])
    if size not in _SIZE or not np.all(lengths == size):
        raise ValueError(
            "not a column of uniform WKB points "
            f"(record lengths {np.unique(lengths)[:5]}); use a geometry library"
        )
    ndim = _SIZE[size]

    raw = np.frombuffer(val_buf, dtype=np.uint8, offset=int(offs[0]), count=n * size)
    raw = raw.reshape(n, size)

    if not np.all(raw[:, 0] == raw[0, 0]):
        raise ValueError("mixed byte order in geometry column")
    little = bool(raw[0, 0])

    # Coordinates start at byte 5; copy() because the view is not 8-byte aligned.
    coords = raw[:, 5 : 5 + 8 * ndim].copy().view(np.dtype("<f8" if little else ">f8"))
    return coords.astype(np.float64, copy=False)


def points_to_array(column):
    """Arrow binary Array/ChunkedArray of WKB points -> (n, 2|3) float64."""
    chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
    parts = [_decode_chunk(c) for c in chunks if len(c)]
    if not parts:
        return np.empty((0, 2))
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


# end of file
