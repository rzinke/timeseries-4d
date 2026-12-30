# -*- coding: utf-8 -*-
"""Inspect wide GeoParquet files of point timeseries, without loading data.

The expected layout (one row per site, one column per epoch):

    D20180222  D20180306  ...  geometry  defo_lin_EURA  ...
    float      float           binary    float

Everything here comes from the file *footer*: the schema, the row-group
table, and the key-value metadata. No data column is ever read.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

import numpy as np

from ..protocols import ArrayLike, CRSLike, EpochLike

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from ._wkb import points_to_array
except ImportError as err:
    raise ImportError(
        "ts4d.io.parquet needs pyarrow: `pip install ts4d[parquet]` "
        "or `conda install pyarrow`."
    ) from err


from ..collection import PointCollection

# Epoch columns are named D<YYYYMMDD>, e.g. D20180222
EPOCH_NAME = re.compile(r"^D(\d{4})(\d{2})(\d{2})$")

# GeoParquet 1.0 stores geometries as WKB. Later versions add native
# encodings (struct columns), which ts4d does not decode.
SUPPORTED_ENCODINGS = ("WKB",)


def _fmt_bytes(n: int) -> str:
    """Bytes as GB, MB or kB, whichever reads best."""
    for unit, size in (("GB", 1e9), ("MB", 1e6)):
        if n >= size:
            return f"{n / size:.2f} {unit}"
    return f"{n / 1e3:.0f} kB"


#################### SELECTION ####################
class Selection:
    """Which sites and which epochs of one ParquetSource to read.

    Made by `ParquetSource.select`, never by hand. All arrays are read-only.

        sites          (n,) int64   row indices in the file, sorted and unique
        epochs         (m,) datetime64[D]   the chosen epochs themselves
        epoch_indices  (m,) int64   positions into `ParquetSource.epochs`
        row_groups  (g,) int64   row groups that hold the chosen sites
        source      Path         the file these indices belong to
    """

    __slots__ = ("_sites", "_epoch_indices", "_epochs", "_row_groups", "_source")

    def __init__(self, *, sites, epoch_indices, epochs, row_groups, source):
        self._sites = self._frozen_(sites, np.int64)
        self._epoch_indices = self._frozen_(epoch_indices, np.int64)
        self._epochs = self._frozen_(epochs, "datetime64[D]")
        self._row_groups = self._frozen_(row_groups, np.int64)
        self._source = source

    @staticmethod
    def _frozen_(arr, dtype):
        arr = np.asarray(arr, dtype=dtype)
        arr.flags.writeable = False
        return arr

    @property
    def sites(self) -> np.ndarray:
        return self._sites

    @property
    def epochs(self) -> np.ndarray:
        return self._epochs

    @property
    def epoch_indices(self) -> np.ndarray:
        return self._epoch_indices

    @property
    def row_groups(self) -> np.ndarray:
        return self._row_groups

    @property
    def source(self):
        return self._source

    @property
    def n_sites(self) -> int:
        return len(self._sites)

    @property
    def n_epochs(self) -> int:
        return len(self._epochs)

    def __repr__(self):
        if self.n_sites == 0:
            return f"<Selection EMPTY: 0 sites, {self.n_epochs} epochs>"
        return (
            f"<Selection {self.n_sites:,} sites x {self.n_epochs} epochs, "
            f"{len(self._row_groups)} row groups>"
        )


#################### PARQUET SOURCE ####################
class ParquetSource:
    """A handle on a wide GeoParquet file. Holds metadata, never bulk data.

    Parameters
    ----------
    path : str | Path
        The parquet file.

    Attributes of interest (all read-only)
    --------------------------------------
    n_sites, n_epochs, n_row_groups
    epochs          (T,) datetime64[D], chronological
    epoch_columns   column names in the same chronological order
    attr_columns    {name: type} for every non-epoch, non-geometry column
    geometry_column, geometry_encoding, geometry_supported
    file_crs_status 'declared' | 'default' | 'unknown'
    file_crs, file_crs_name, file_bbox
    notes           things worth knowing before you read the data

    Call `summary()` for a printable overview.
    """

    def __init__(self, path):
        self._path = Path(path)
        self._pf = pq.ParquetFile(self._path, memory_map=True)
        self._notes = []

        self._read_metadata_()
        self._read_columns_()
        self._read_geo_()
        self._note_scale_factors_()
        self._read_row_groups_()

    ## Reading the footer
    def _read_metadata_(self):
        """Key-value metadata from the schema. JSON values are parsed."""
        raw = self._pf.schema_arrow.metadata or {}
        self._metadata = {}
        for key, val in raw.items():
            key = key.decode("utf-8", "replace")
            text = val.decode("utf-8", "replace")
            try:
                self._metadata[key] = json.loads(text)
            except json.JSONDecodeError:
                self._metadata[key] = text

    def _read_columns_(self):
        """Split the schema into epoch columns and everything else."""
        epochs, fields, others = [], [], {}

        for field in self._pf.schema_arrow:
            match = EPOCH_NAME.match(field.name)
            if match is None:
                others[field.name] = field
                continue
            try:
                epoch = np.datetime64(f"{match[1]}-{match[2]}-{match[3]}", "D")
            except ValueError:
                # Named like an epoch but not a date: do not guess
                raise ValueError(
                    f"column {field.name!r} is named like an epoch "
                    f"(D<YYYYMMDD>) but is not a valid date"
                ) from None
            epochs.append(epoch)
            fields.append(field)

        # Sort chronologically: column order in a file is not guaranteed
        order = np.argsort(epochs)
        self._epochs = np.array(epochs, dtype="datetime64[D]")[order]
        self._epoch_fields = [fields[i] for i in order]
        self._epochs.flags.writeable = False

        if len(self._epochs) == 0:
            self._notes.append("no epoch columns found (expected names like D20180222)")
        elif [f.name for f in fields] != [f.name for f in self._epoch_fields]:
            self._notes.append(
                "epoch columns are not in chronological order in the file"
            )

        self._others = others

    def _note_scale_factors_(self):
        """Warn if the file carries per-column scale factors, which ts4d
        does not apply (it returns stored values as they are)."""
        cm = self._metadata.get("columns_metadata")
        if cm is None:
            return
        has_scale = "scale" in json.dumps(cm)
        self._notes.append(
            "the file has 'columns_metadata'"
            + (" mentioning 'scale'" if has_scale else "")
            + ": ts4d does NOT apply scale factors, values are returned "
            "as stored. Multiply them yourself if the metadata says so"
        )

    def _read_geo_(self):
        """The GeoParquet 'geo' entry: geometry column, encoding, CRS, bbox."""
        self._geometry_column = None
        self._geometry_encoding = None
        self._crs = None
        self._crs_status = "default"
        self._bbox = None

        geo = self._metadata.get("geo")
        if not isinstance(geo, dict):
            self._notes.append(
                "no usable 'geo' metadata: the geometry column and CRS "
                "cannot be identified"
            )
            self._crs_status = "unknown"
            return

        primary = geo.get("primary_column", "geometry")
        column_meta = geo.get("columns", {}).get(primary, {})

        if primary not in self._others:
            self._notes.append(
                f"geo metadata names geometry column {primary!r}, "
                f"which is not in the file"
            )
        else:
            self._geometry_column = primary
            self._geometry_encoding = column_meta.get("encoding")
            if not self.geometry_supported:
                self._notes.append(
                    f"geometry encoding {self._geometry_encoding!r} "
                    f"(column type {self._others[primary].type}) is not "
                    f"supported; ts4d reads WKB"
                )

        # GeoParquet: a missing 'crs' key means OGC:CRS84 (lon/lat WGS84),
        # but an explicit null means "unknown". They are different.
        if "crs" in column_meta:
            self._crs = column_meta["crs"]
            self._crs_status = "unknown" if self._crs is None else "declared"
        else:
            self._crs_status = "default"
        if self._crs_status == "unknown":
            self._notes.append("the file states that its CRS is unknown")

        bbox = column_meta.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) in (4, 6):
            self._bbox = tuple(float(v) for v in bbox)

    def _read_row_groups_(self):
        """Row counts and uncompressed sizes of each row group."""
        md = self._pf.metadata
        groups = [md.row_group(i) for i in range(md.num_row_groups)]

        self._rows = np.array([g.num_rows for g in groups], dtype=np.int64)
        self._group_bytes = np.array(
            [g.total_byte_size for g in groups], dtype=np.int64
        )
        self._bounds = np.concatenate([[0], np.cumsum(self._rows)])
        for arr in (self._rows, self._group_bytes, self._bounds):
            arr.flags.writeable = False

        # Codec of the first row group's first column (they normally agree)
        self._compression = groups[0].column(0).compression.lower() if groups else None

    ## File and shape
    @property
    def path(self) -> Path:
        return self._path

    @property
    def n_sites(self) -> int:
        return int(self._pf.metadata.num_rows)

    @property
    def n_epochs(self) -> int:
        return len(self._epochs)

    @property
    def n_row_groups(self) -> int:
        return len(self._rows)

    @property
    def row_group_rows(self) -> np.ndarray:
        """Number of rows in each row group, (G,)."""
        return self._rows

    @property
    def row_group_bounds(self) -> np.ndarray:
        """Row index where each group starts, plus the total: (G + 1,).
        Group g holds rows row_group_bounds[g] : row_group_bounds[g + 1]."""
        return self._bounds

    ## Epochs and attributes
    @property
    def epochs(self) -> np.ndarray:
        return self._epochs

    @property
    def epoch_columns(self) -> tuple:
        return tuple(f.name for f in self._epoch_fields)

    @property
    def epoch_types(self) -> tuple:
        """Distinct column types among the epoch columns, e.g. ('float',)."""
        return tuple(sorted({str(f.type) for f in self._epoch_fields}))

    @property
    def attr_columns(self) -> dict:
        """{name: type} of all columns that are neither epochs nor geometry."""
        return {
            name: str(field.type)
            for name, field in self._others.items()
            if name != self._geometry_column
        }

    @property
    def metadata(self) -> dict:
        """All key-value schema metadata, JSON-parsed where possible."""
        return self._metadata

    ## Geometry and CRS
    @property
    def geometry_column(self) -> str | None:
        return self._geometry_column

    @property
    def geometry_encoding(self) -> str | None:
        return self._geometry_encoding

    @property
    def geometry_supported(self) -> bool:
        """True if the geometry is WKB stored in a binary column."""
        if self._geometry_column is None:
            return False
        col_type = self._others[self._geometry_column].type
        is_binary = pa.types.is_binary(col_type) or pa.types.is_large_binary(col_type)
        return self._geometry_encoding in SUPPORTED_ENCODINGS and is_binary

    @property
    def file_crs_status(self) -> str:
        """'declared' (a CRS is given), 'default' (no entry: by the
        GeoParquet spec this means OGC:CRS84, lon/lat WGS84) or 'unknown'
        (explicitly null, or no geo metadata at all)."""
        return self._crs_status

    @property
    def file_crs(self):
        """The CRS exactly as stored (PROJJSON dict), or None."""
        return self._crs

    @property
    def file_crs_name(self) -> str | None:
        """A short label for the file's CRS, read from the metadata alone."""
        if self._crs_status == "default":
            return "OGC:CRS84"
        crs = self._crs
        if isinstance(crs, dict):
            ident = crs.get("id")
            if isinstance(ident, dict) and "authority" in ident and "code" in ident:
                return f"{ident['authority']}:{ident['code']}"
            return crs.get("name")
        if isinstance(crs, str):
            return crs[:60]
        return None

    @property
    def file_crs_kind(self) -> str:
        """'geographic', 'projected' or 'unknown', from the file's CRS entry.

        A missing entry is OGC:CRS84 by the GeoParquet spec, hence geographic.
        An explicit null, or a CRS type this does not recognise, is 'unknown'.
        """
        if self._crs_status == "default":
            return "geographic"
        if isinstance(self._crs, dict):
            kind = str(self._crs.get("type", ""))
            if "Geographic" in kind:
                return "geographic"
            if "Projected" in kind:
                return "projected"
        return "unknown"

    @property
    def file_bbox(self) -> tuple | None:
        """Extent stored in the metadata (xmin, ymin, xmax, ymax), if any.
        Free to read, but only as trustworthy as the program that wrote it."""
        return self._bbox

    ## Sizes and memory planning
    @property
    def file_nbytes(self) -> int:
        return self._path.stat().st_size

    @property
    def encoded_nbytes(self) -> int:
        """Column data after Parquet's *encoding* (dictionary, run-length,
        bit-packing) but before the compression codec. The format calls this
        "uncompressed", which misleads: it is NOT the size in memory (for the
        epoch columns that is `cube_nbytes`). A large gap between the two
        means the data are repetitive or contain many nulls."""
        return int(self._group_bytes.sum())

    def compressed_nbytes(self) -> int:
        """Compressed bytes of all column chunks. Reads footer entries only,
        but loops over every column of every row group."""
        md = self._pf.metadata
        total = 0
        for i in range(md.num_row_groups):
            group = md.row_group(i)
            for j in range(group.num_columns):
                total += group.column(j).total_compressed_size
        return int(total)

    @property
    def compression(self) -> str | None:
        return self._compression

    @cached_property
    def epoch_null_counts(self):
        """Nulls in each epoch column (chronological), from the row-group
        statistics, or None if the writer did not record them.

        Counts *nulls* only. A NaN is a value, not a null, and is never
        counted, so a file that marks gaps with NaN reports zeros here.
        """
        md = self._pf.metadata
        if md.num_row_groups == 0 or self.n_epochs == 0:
            return None

        # Map column name -> position in the row-group tables (flat columns)
        first = md.row_group(0)
        position = {first.column(j).path_in_schema: j for j in range(first.num_columns)}

        counts = np.zeros(self.n_epochs, dtype=np.int64)
        for g in range(md.num_row_groups):
            group = md.row_group(g)
            for t, name in enumerate(self.epoch_columns):
                stats = group.column(position[name]).statistics
                if stats is None or not stats.has_null_count:
                    return None
                counts[t] += stats.null_count
        counts.flags.writeable = False
        return counts

    @property
    def cube_nbytes(self) -> int:
        """Memory for the full (N, T, 1) values cube if every site and epoch
        were loaded, using the epoch columns' own float width (else 4 bytes)."""
        return self.n_sites * self.n_epochs * self._cube_itemsize_()

    def _cube_dtype_(self) -> np.dtype:
        """Float dtype of the values cube: as wide as the widest epoch column."""
        return np.dtype(f"float{8 * self._cube_itemsize_()}")

    @staticmethod
    def _np_dtype_(arrow_type) -> np.dtype:
        """NumPy dtype that an Arrow column type converts to."""
        return pa.array([], type=arrow_type).to_numpy(zero_copy_only=False).dtype

    def _cube_itemsize_(self) -> int:
        """Bytes per value in the cube: the widest float epoch column, else 4."""
        widths = [
            f.type.bit_width // 8
            for f in self._epoch_fields
            if pa.types.is_floating(f.type)
        ]
        return max(widths) if widths else 4

    @property
    def notes(self) -> tuple:
        return tuple(self._notes)

    ## Coordinates (built in memory, on first use)
    @cached_property
    def coords(self) -> np.ndarray:
        """Decoded geometry: (N, 2) or (N, 3) float64, read-only.

        Built once per ParquetSource, in memory, the first time it is needed
        (by a spatial `select`, or by asking for this attribute). Only the
        geometry column is read, and nothing is written to disk.
        """
        if self._geometry_column is None:
            raise ValueError(
                "cannot read coordinates: the file's geometry column was "
                "not identified (no usable 'geo' metadata)"
            )
        if not self.geometry_supported:
            raise ValueError(
                f"cannot read coordinates: geometry encoding "
                f"{self._geometry_encoding!r} is not supported "
                f"(ts4d reads WKB)"
            )

        out = None
        for g in range(self.n_row_groups):
            table = self._pf.read_row_group(g, columns=[self._geometry_column])
            part = points_to_array(table.column(0))
            if out is None:
                out = np.empty((self.n_sites, part.shape[1]), dtype=np.float64)
            out[self._bounds[g] : self._bounds[g + 1]] = part
            del table
        if out is None:
            out = np.empty((0, 2), dtype=np.float64)

        out.flags.writeable = False
        self._check_declared_bbox_(out)
        return out

    def _check_declared_bbox_(self, coords):
        """Compare the decoded bounds with the bbox the file declares.

        A free cross-check: if x and y were swapped when the file was
        written, the decoded bounds will not sit inside the declared one.
        A declared bbox may be larger than the data; it may not be smaller.
        """
        if self._bbox is None or len(coords) == 0:
            return
        half = len(self._bbox) // 2  # 4 values: xmin ymin xmax ymax;
        d_min = np.array(self._bbox[0:2])  # 6 values add zmin and zmax
        d_max = np.array(self._bbox[half : half + 2])
        lo, hi = coords[:, :2].min(axis=0), coords[:, :2].max(axis=0)
        tol = 1e-3 * (hi - lo) + 1e-6
        if np.any(lo < d_min - tol) or np.any(hi > d_max + tol):
            self._notes.append(
                f"decoded coordinates (x {lo[0]:g}..{hi[0]:g}, "
                f"y {lo[1]:g}..{hi[1]:g}) extend beyond the file's declared "
                f"bbox (x {d_min[0]:g}..{d_max[0]:g}, "
                f"y {d_min[1]:g}..{d_max[1]:g}). Were x and y swapped?"
            )

    @cached_property
    def bounds(self) -> tuple:
        """(xmin, ymin, xmax, ymax) of the decoded coordinates."""
        if self.n_sites == 0:
            raise ValueError("the file has no sites")
        xy = self.coords[:, :2]
        return (
            float(xy[:, 0].min()),
            float(xy[:, 1].min()),
            float(xy[:, 0].max()),
            float(xy[:, 1].max()),
        )

    ## Selection
    def select(
        self,
        *,
        bbox: tuple[float, float, float, float] | None = None,
        start: EpochLike | None = None,
        stop: EpochLike | None = None,
        every: int | None = None,
        sites: ArrayLike | None = None,
    ) -> "Selection":
        """Choose sites and epochs without reading any epoch data.

        Parameters
        ----------
        bbox : (xmin, ymin, xmax, ymax) | None
            Sites inside this box, in the file's own coordinates (x is
            longitude or easting, y is latitude or northing). Builds the
            coordinate index on first use.
        start, stop : date-like | None
            Epochs in the half-open interval [start, stop). Anything NumPy
            reads as a date works: "2019-01-01", "2019-01", a datetime64.
        every : int | None
            Keep every n-th epoch of those left after start/stop.
        sites : bool mask (N,) | int indices | None
            Restrict to these sites. Combined with `bbox` by intersection.

        Returns
        -------
        Selection
            Sites are sorted and unique. Zero sites is allowed (an area with
            no points); zero epochs is an error.

        Raises
        ------
        ValueError
            If `bbox` does not overlap the file's bounds at all (the usual
            sign of x and y swapped), or no epoch falls in the date range.
        """
        # ---- sites
        if bbox is None and sites is None:
            site_idx = np.arange(self.n_sites)
        else:
            keep = np.ones(self.n_sites, dtype=bool)
            if bbox is not None:
                xmin, ymin, xmax, ymax = self._check_bbox_(bbox)
                x, y = self.coords[:, 0], self.coords[:, 1]
                keep &= (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
            if sites is not None:
                keep &= self._as_site_mask_(sites)
            site_idx = np.flatnonzero(keep)

        # ---- epochs
        keep_t = np.ones(self.n_epochs, dtype=bool)
        if start is not None:
            keep_t &= self._epochs >= np.datetime64(start, "D")
        if stop is not None:
            keep_t &= self._epochs < np.datetime64(stop, "D")
        epoch_idx = np.flatnonzero(keep_t)
        if every is not None:
            if (
                isinstance(every, bool)
                or not isinstance(every, (int, np.integer))
                or every < 1
            ):
                raise ValueError(f"every must be an integer >= 1, got {every!r}")
            epoch_idx = epoch_idx[::every]
        if len(epoch_idx) == 0:
            raise ValueError(
                f"no epochs between start={start!r} and stop={stop!r}. "
                f"The file covers {self._epochs[0]} .. {self._epochs[-1]}"
            )

        # ---- which row groups hold the chosen sites
        groups = np.unique(np.searchsorted(self._bounds, site_idx, side="right") - 1)

        return Selection(
            sites=site_idx,
            epoch_indices=epoch_idx,
            epochs=self._epochs[epoch_idx],
            row_groups=groups,
            source=self._path,
        )

    def _check_bbox_(self, bbox):
        """Validate a bbox, and refuse one that misses the data entirely."""
        try:
            xmin, ymin, xmax, ymax = (float(v) for v in bbox)
        except (TypeError, ValueError):
            raise ValueError(
                f"bbox must be four numbers (xmin, ymin, xmax, ymax), " f"got {bbox!r}"
            ) from None
        if not np.all(np.isfinite([xmin, ymin, xmax, ymax])):
            raise ValueError(f"bbox must be finite, got {bbox!r}")
        if xmin > xmax or ymin > ymax:
            raise ValueError(
                f"bbox must satisfy xmin <= xmax and ymin <= ymax, got {bbox!r}. "
                f"Boxes crossing the antimeridian are not supported."
            )

        # A box that misses the whole file is almost always a mix-up
        # (x and y swapped, wrong units), not a question about empty space.
        e = self.bounds
        if xmax < e[0] or xmin > e[2] or ymax < e[1] or ymin > e[3]:
            raise ValueError(
                f"bbox {bbox!r} does not overlap the file's bounds "
                f"(x {e[0]:g}..{e[2]:g}, y {e[1]:g}..{e[3]:g}). "
                f"Were x and y swapped, or are the units different?"
            )
        return xmin, ymin, xmax, ymax

    def _as_site_mask_(self, sites) -> np.ndarray:
        """A boolean mask or an array of indices, as a boolean mask (N,)."""
        arr = np.asarray(sites)
        if arr.size == 0:  # [] has float dtype, but is clear
            return np.zeros(self.n_sites, dtype=bool)
        if arr.dtype == bool:
            if arr.shape != (self.n_sites,):
                raise ValueError(
                    f"a boolean sites mask must have shape ({self.n_sites},), "
                    f"got {arr.shape}"
                )
            return arr
        if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError(
                "sites must be a boolean mask or a 1D array of integer indices"
            )
        if len(arr) and (arr.min() < 0 or arr.max() >= self.n_sites):
            raise ValueError(f"site indices must lie in 0..{self.n_sites - 1}")
        mask = np.zeros(self.n_sites, dtype=bool)
        mask[arr] = True
        return mask

    def describe_selection(self, selection: "Selection") -> str:
        """What reading this selection would cost, before reading anything.

        'decodes' is the epoch data of every row group the sites fall in,
        because Parquet can only be read a whole row group at a time. 'holds'
        is what the result keeps. A big gap between them means the sites are
        scattered over many row groups.
        """
        itemsize = self._cube_itemsize_()
        rows = int(self._rows[selection.row_groups].sum())
        decoded = rows * selection.n_epochs * itemsize
        kept = selection.n_sites * selection.n_epochs * itemsize

        lines = [
            f"Selection: {selection.n_sites:,} of {self.n_sites:,} sites, "
            f"{selection.n_epochs} of {self.n_epochs} epochs",
            f"  epochs        {selection.epochs[0]} .. {selection.epochs[-1]}",
            f"  row groups    {len(selection.row_groups)} of "
            f"{self.n_row_groups} touched",
        ]

        if selection.n_sites == 0:
            lines.append(
                "  reading       nothing to read: no sites fall inside "
                "this selection"
            )
            # The bounds is quoted only if it is already known; describing a
            # selection should never trigger the coordinate build.
            bounds = self.__dict__.get("bounds")
            if bounds is not None:
                lines.append(
                    f"  NOTE          the file's bounds is x {bounds[0]:g}.."
                    f"{bounds[2]:g}, y {bounds[1]:g}..{bounds[3]:g}, but "
                    f"points fill only part of it: they exist where stable "
                    f"scatterers were found, so areas such as water can be "
                    f"empty"
                )
        else:
            lines.append(
                f"  reading       decodes about {_fmt_bytes(decoded)} of "
                f"epoch data; the result holds {_fmt_bytes(kept)}"
            )
        return "\n".join(lines)

    ## Reading
    def read(
        self,
        selection: "Selection",
        *,
        components: Sequence[str],
        crs: CRSLike | None = None,
        attrs: Sequence[str] = (),
        height: str | None = None,
        max_bytes: int | None = None,
        verbose: bool = False,
    ) -> "PointCollection":
        """Load a selection into a PointCollection.

        Only the row groups the selection touches are read, and inside them
        only the chosen epoch columns and the attributes you name. Peak
        memory is the result plus one row group's worth of those columns.
        Coordinates come from the in-memory index (`coords`), so the geometry
        is not read a second time.

        Parameters
        ----------
        selection : Selection
            From `select` on this same ParquetSource.
        components : sequence of str
            Labels for the values, e.g. ("LOS",). Required, because the file
            does not say what its displacement is.
        crs : GeoProjection | None
            None (default) takes the CRS the file declares, and raises if the
            file declares none. Pass a crs to override the file, or to supply
            one the file lacks (an empty `GeoProjection()` means explicitly
            unknown). A crs that contradicts the file's geographic/projected
            kind is refused.
        attrs : sequence of str
            Attribute columns to load into `site_attrs`. Dtypes are kept,
            except that an integer column containing nulls becomes float
            with NaN.
        height : str | None
            Attribute column to use as the z coordinate, e.g. "height". It
            is not added to `site_attrs` unless it is also listed in `attrs`.
        max_bytes : int | None
            Refuse, before allocating anything, if the result would be larger
            than this many bytes. Default None: no limit. The error says how
            big the result would be, so you can narrow the selection (bbox,
            dates, `every`).
        verbose : bool
            Report progress, one line per row group.

        Returns
        -------
        PointCollection
            Sites in file order, epochs chronological. Nulls become NaN.
        """
        # ---- check every argument before touching any data
        if not isinstance(selection, Selection):
            raise TypeError(
                f"selection must be a Selection made by select(), "
                f"got {type(selection).__name__}"
            )
        if Path(selection.source).resolve() != self._path.resolve():
            raise ValueError(
                f"this selection was made from a different file "
                f"({Path(selection.source).name})"
            )
        if isinstance(attrs, str):
            raise TypeError(
                f"attrs must be a list of column names, not the string "
                f"{attrs!r}. Did you mean [{attrs!r}]?"
            )
        attrs = list(dict.fromkeys(attrs))  # no repeats, keep order
        available = self.attr_columns
        unknown = [a for a in attrs if a not in available]
        if unknown:
            raise ValueError(
                f"unknown attribute column(s) {unknown}. "
                f"Available: {', '.join(available)}"
            )
        if height is not None and height not in available:
            raise ValueError(
                f"height column {height!r} not found. "
                f"Available: {', '.join(available)}"
            )
        crs = self._resolve_crs_(crs)

        # ---- the size guard: coordinates + cube + attributes, before any allocation
        n, m = selection.n_sites, selection.n_epochs
        need = n * 3 * 8 + n * m * self._cube_dtype_().itemsize
        need += sum(n * self._np_dtype_(self._others[a].type).itemsize for a in attrs)
        if max_bytes is not None and need > max_bytes:
            raise MemoryError(
                f"this selection would need {_fmt_bytes(need)} "
                f"({n:,} sites x {m} epochs), over max_bytes="
                f"{_fmt_bytes(max_bytes)}. Narrow it with bbox, start/stop "
                f"or every, or raise max_bytes"
            )

        # Raises a clear error here if the geometry cannot be decoded
        xy = self.coords[selection.sites]

        # ---- allocate the result
        epoch_names = [self.epoch_columns[j] for j in selection.epoch_indices]
        values = np.empty((n, m, 1), dtype=self._cube_dtype_())
        attr_arrays = {
            name: np.empty(n, dtype=self._np_dtype_(self._others[name].type))
            for name in attrs
        }
        height_array = np.empty(n, dtype=np.float64) if height else None
        wanted = epoch_names + list(dict.fromkeys(attrs + ([height] if height else [])))

        # ---- read one row group at a time, keep only the chosen rows.
        # selection.sites is sorted, so each group's sites are one slice.
        sites = selection.sites
        n_groups = len(selection.row_groups)
        for k, g in enumerate(selection.row_groups):
            first, last = self._bounds[g], self._bounds[g + 1]
            lo, hi = np.searchsorted(sites, [first, last])
            local = sites[lo:hi] - first
            if verbose:
                print(
                    f"Reading row group {k + 1}/{n_groups} "
                    f"(file group {g}): {hi - lo:,} sites"
                )

            table = self._pf.read_row_group(int(g), columns=wanted)
            for j, name in enumerate(epoch_names):
                values[lo:hi, j, 0] = table.column(name).to_numpy()[local]
            for name in attrs:
                self._store_(
                    attr_arrays, name, lo, hi, table.column(name).to_numpy()[local]
                )
            if height_array is not None:  # guard the thing being written
                height_array[lo:hi] = table.column(height).to_numpy()[local]
            del table

        # ---- assemble, through the constructor the file's CRS calls for
        x, y = xy[:, 0], xy[:, 1]
        z = xy[:, 2] if xy.shape[1] == 3 else None  # 3D geometry
        if height_array is not None:
            z = height_array  # explicit wins

        # Spelled out rather than unpacked from a dict: the three calls differ
        # only in how they take the position, and a heterogeneous **kwargs
        # cannot be type-checked at the call site.
        kind = self.file_crs_kind
        if kind == "geographic":
            return PointCollection.from_lonlat(
                lon=x,
                lat=y,
                height=z,
                epochs=selection.epochs,
                values=values,
                components=components,
                crs=crs,
                site_attrs=attr_arrays,
            )
        if kind == "projected":
            return PointCollection.from_xy(
                x=x,
                y=y,
                height=z,
                epochs=selection.epochs,
                values=values,
                components=components,
                crs=crs,
                site_attrs=attr_arrays,
            )
        # CRS unknown to the file: no named constructor can be justified
        coords = xy[:, :2] if z is None else np.column_stack([x, y, z])
        return PointCollection(
            coords=coords,
            epochs=selection.epochs,
            values=values,
            components=components,
            crs=crs,
            site_attrs=attr_arrays,
        )

    @staticmethod
    def _store_(arrays, name, lo, hi, column):
        """Write a column slice into its output array, widening the array if
        needed (an integer column with nulls arrives as float with NaN)."""
        arr = arrays[name]
        if column.dtype != arr.dtype:
            common = np.result_type(arr.dtype, column.dtype)
            if common != arr.dtype:
                arr = arr.astype(common)
                arrays[name] = arr
        arr[lo:hi] = column

    def _resolve_crs_(self, crs):
        """The crs to use: the caller's (checked), else the file's own."""
        if crs is not None:
            return self._check_crs_matches_file_(crs)
        if self._crs_status == "unknown":
            raise ValueError(
                "this file does not declare a CRS, so crs= must be given "
                "(an empty GeoProjection() means 'explicitly unknown')"
            )
        return self._crs_from_file_()

    def _crs_from_file_(self):
        """Build a GeoProjection from the file's declared CRS.

        The only place in ts4d.io that needs GDAL, imported here so that
        importing the package never does.
        """
        try:
            from osgeo import osr
            from ..geoprojection import GeoProjection
        except ImportError as e:
            raise ImportError(
                f"building the file's CRS needs GDAL "
                f"({e}). Pass crs= explicitly instead."
            ) from e
        osr.UseExceptions()
        # A missing GeoParquet crs key means OGC:CRS84; otherwise PROJJSON.
        # If GDAL rejects the PROJJSON, fall back on the authority code it
        # declares (e.g. EPSG:32632), if there is one.
        if self._crs_status == "default":
            candidates = ["OGC:CRS84"]
        else:
            candidates = [
                self._crs if isinstance(self._crs, str) else json.dumps(self._crs)
            ]
            ident = self._crs.get("id") if isinstance(self._crs, dict) else None
            if isinstance(ident, dict) and "authority" in ident and "code" in ident:
                candidates.append(f"{ident['authority']}:{ident['code']}")
        srs, last = None, None
        for spec in candidates:
            trial = osr.SpatialReference()
            try:
                trial.SetFromUserInput(spec)
                srs = trial
                break
            except RuntimeError as e:
                last = e
        if srs is None:
            raise ValueError(
                f"GDAL could not read the file's CRS ({last}). "
                f"Pass crs= explicitly instead."
            )
        # x = lon/easting always, see PointCollection's docstring
        srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
        return GeoProjection(srs)

    def _check_crs_matches_file_(self, crs):
        """The crs given must not contradict the CRS the file declares."""
        crs = PointCollection._check_crs_(crs)  # refuses strings etc.
        file_kind = self.file_crs_kind
        given = PointCollection._crs_kind_(crs)
        if file_kind != "unknown" and given != "undefined" and given != file_kind:
            raise ValueError(
                f"crs does not match the file: the file declares "
                f"{self.file_crs_name} ({file_kind} coordinates), but the "
                f"crs given is {given}"
            )
        return crs

    ## Handle management
    def close(self):
        self._pf.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    ## Display
    def summary(self) -> str:
        """A printable overview of everything the footer says."""

        def gb(n):
            return f"{n / 1e9:.2f} GB"

        lines = [f"ParquetSource: {self._path.name}"]
        codec = (
            f"before the {self._compression} codec"
            if self._compression
            else "not compressed"
        )
        lines.append(
            f"  file         {gb(self.file_nbytes)} on disk; "
            f"{gb(self.encoded_nbytes)} after encoding, {codec}"
        )
        if self.n_row_groups:
            lines.append(
                f"  sites        {self.n_sites:,} in {self.n_row_groups} row "
                f"groups of {self._rows.min():,}-{self._rows.max():,} rows"
            )
        else:
            lines.append(f"  sites        {self.n_sites:,} (no row groups)")

        if self.n_epochs:
            line = (
                f"  epochs       {self.n_epochs}, {self._epochs[0]} .. "
                f"{self._epochs[-1]} ({', '.join(self.epoch_types)})"
            )
            if self.n_epochs > 1:
                gaps = np.diff(self._epochs).astype(int)
                line += (
                    f"\n               step: median {int(np.median(gaps))} d "
                    f"(min {gaps.min()}, max {gaps.max()})"
                )
            lines.append(line)
        else:
            lines.append("  epochs       none")

        if self.n_epochs:
            nulls = self.epoch_null_counts
            if nulls is None:
                lines.append(
                    "  nulls        not recorded in the file "
                    "(NaN values are never counted as nulls)"
                )
            elif nulls.sum() == 0:
                lines.append(
                    "  nulls        none recorded (NaN values are not "
                    "nulls: gaps stored as NaN do not show here)"
                )
            else:
                total = int(nulls.sum())
                frac = total / (self.n_sites * self.n_epochs)
                lines.append(
                    f"  nulls        {total:,} ({frac:.1%} of the cube); "
                    f"per epoch {nulls.min():,}-{nulls.max():,} "
                    f"(NaN values are not counted)"
                )

        if self.attr_columns:
            attrs = ", ".join(f"{k} ({v})" for k, v in self.attr_columns.items())
            lines.append(f"  attributes   {attrs}")
        else:
            lines.append("  attributes   none")

        if self._geometry_column:
            support = "supported" if self.geometry_supported else "NOT supported"
            lines.append(
                f"  geometry     {self._geometry_column!r}, "
                f"{self._geometry_encoding} ({support})"
            )
        else:
            lines.append("  geometry     not identified")

        crs = self.file_crs_name or "not stated"
        lines.append(f"  file crs     {self._crs_status}: {crs}")
        if self._bbox is not None:
            lines.append("  file bbox    " + ", ".join(f"{v:g}" for v in self._bbox))
        lines.append(
            f"  values cube  {gb(self.cube_nbytes)} in memory to hold every "
            f"site and epoch (N x T x 1)"
        )
        for note in self._notes:
            lines.append(f"  NOTE         {note}")
        return "\n".join(lines)

    def __repr__(self):
        return (
            f"<ParquetSource {self._path.name}: {self.n_sites:,} sites x "
            f"{self.n_epochs} epochs, {self.n_row_groups} row groups>"
        )


# end of file
