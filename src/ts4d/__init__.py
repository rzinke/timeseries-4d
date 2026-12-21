# -*- coding: utf-8 -*-
"""ts4d: scattered 3D points carrying displacement timeseries.

Importing `ts4d` needs NumPy only. File readers live in `ts4d.io`, which needs
pyarrow and is not imported here.
"""

from .collection import PointCollection
from .series import PointSeries

__all__ = ["PointCollection", "PointSeries"]
__version__ = "0.5.0"
