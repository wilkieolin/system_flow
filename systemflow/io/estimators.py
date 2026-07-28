"""
Copyright 2025, UChicago Argonne LLC.
Please refer to 'license' in the root directory for details and disclosures.

Estimators: turn empirical data into model parameters, with provenance.

Several SystemFlow parameters are functions or objects fit from measured data --
the canonical example is ``"complexity (fn)"``, which maps a message size to an
operation count and is (per the HEP workflow) a polynomial fit to empirical
wall-time measurements. Classifiers likewise fit efficiency curves from CSV.

An :class:`Estimator` formalizes that pattern. It is:

  * **callable** -- so it drops straight into a parameter slot, and
  * **self-describing** -- ``.provenance()`` returns the ``$estimator`` spec
    (including fitted coefficients and the data source) needed to reproduce it.

Because provenance carries the fitted coefficients, a dumped model reloads
without needing the original data file, yet still records where the numbers came
from. Refitting against fresh data (calibration, Phase 4) reuses the same specs.

Referenced from a model document via a ``$estimator`` tag on a parameter value::

    "complexity (fn)":
      $estimator: polynomial
      degree: 2
      file: wall_time.csv      # relative to the model file
      x: "size (B)"
      y: "wall time (s)"

or, once fitted / hand-specified, directly by coefficients::

    "complexity (fn)": {$estimator: polynomial, degree: 2, coef: [0.0, 1.0, 0.0]}
"""

import numpy as np
import pandas as pd


class Estimator:
    """Base class for data-derived, self-describing parameter values."""

    def __call__(self, x):  # pragma: no cover - abstract
        raise NotImplementedError

    def provenance(self) -> dict:  # pragma: no cover - abstract
        """Return the ``$estimator`` spec that reconstructs this estimator."""
        raise NotImplementedError


class PolynomialComplexity(Estimator):
    """
    Polynomial mapping ``y = c0 + c1*x + c2*x**2 + ...`` fit from data.

    Coefficients are stored lowest-order first (numpy ``polynomial`` convention).
    """

    def __init__(self, coef, degree=None, source: dict = None):
        self.coef = np.asarray(coef, dtype=float)
        self.degree = int(degree) if degree is not None else len(self.coef) - 1
        self.source = source  # optional record of where x/y came from

    @classmethod
    def fit(cls, x, y, degree: int, source: dict = None) -> "PolynomialComplexity":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        coef = np.polynomial.polynomial.polyfit(x, y, degree)
        return cls(coef, degree=degree, source=source)

    @classmethod
    def from_spec(cls, spec: dict, ctx) -> "PolynomialComplexity":
        degree = int(spec.get("degree", 1))
        if "coef" in spec:
            return cls(spec["coef"], degree=degree, source=spec.get("source"))
        x = _field_array(spec, "x", ctx)
        y = _field_array(spec, "y", ctx)
        source = {k: spec[k] for k in ("file", "sheet", "x", "y") if k in spec}
        return cls.fit(x, y, degree, source=source)

    def __call__(self, x):
        return np.polynomial.polynomial.polyval(x, self.coef)

    def provenance(self) -> dict:
        spec = {
            "$estimator": "polynomial",
            "degree": self.degree,
            "coef": [float(c) for c in self.coef],
        }
        if self.source:
            spec["source"] = self.source
        return spec


class Interp1D(Estimator):
    """Monotone (PCHIP) interpolation of ``y`` over ``x``, fit from data."""

    def __init__(self, x, y, source: dict = None):
        from scipy.interpolate import PchipInterpolator
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        order = np.argsort(self.x)
        self._f = PchipInterpolator(self.x[order], self.y[order])
        self.source = source

    @classmethod
    def from_spec(cls, spec: dict, ctx) -> "Interp1D":
        x = _field_array(spec, "x", ctx)
        y = _field_array(spec, "y", ctx)
        source = {k: spec[k] for k in ("file", "sheet", "x", "y") if k in spec}
        return cls(x, y, source=source)

    def __call__(self, x):
        return self._f(x)

    def provenance(self) -> dict:
        spec = {
            "$estimator": "interp1d",
            "x": [float(v) for v in self.x],
            "y": [float(v) for v in self.y],
        }
        if self.source:
            spec["source"] = self.source
        return spec


_ESTIMATORS = {
    "polynomial": PolynomialComplexity,
    "interp1d": Interp1D,
}


def from_spec(spec: dict, ctx) -> Estimator:
    """Build an :class:`Estimator` from a ``$estimator`` reference spec."""
    kind = spec["$estimator"]
    if kind not in _ESTIMATORS:
        raise ValueError(
            f"Unknown $estimator kind {kind!r}. "
            f"Expected one of: {', '.join(sorted(_ESTIMATORS))}."
        )
    return _ESTIMATORS[kind].from_spec(spec, ctx)


def load_data(spec: dict, ctx) -> np.ndarray:
    """
    Resolve a ``$data`` reference to a numpy array.

    Forms:
        {"$data": [1, 2, 3]}                          # inline
        {"$data": "file.csv", "column": "size (B)"}   # one column of a table
        {"$data": "file.xlsx", "sheet": "Sheet1", "column": "wall time (s)"}
    """
    src = spec["$data"]
    if isinstance(src, list):
        return np.asarray(src, dtype=float)
    df = _read_table(ctx.path(src), spec.get("sheet"))
    column = spec.get("column") or spec.get("col")
    series = df[column] if column is not None else df.iloc[:, 0]
    return series.to_numpy(dtype=float)


def _field_array(spec: dict, key: str, ctx) -> np.ndarray:
    """
    Resolve an estimator field (``x`` or ``y``) to a numpy array.

    The field may be an inline list, a ``$data`` reference, or -- when the
    estimator spec itself names a ``file`` -- simply a column name string.
    """
    field = spec[key]
    if isinstance(field, list):
        return np.asarray(field, dtype=float)
    if isinstance(field, dict) and "$data" in field:
        return load_data(field, ctx)
    if isinstance(field, str) and "file" in spec:
        df = _read_table(ctx.path(spec["file"]), spec.get("sheet"))
        return df[field].to_numpy(dtype=float)
    raise ValueError(
        f"Cannot resolve estimator field {key!r}={field!r}: provide an inline "
        f"list, a $data reference, or a column name alongside a 'file' key."
    )


def _read_table(path: str, sheet=None) -> pd.DataFrame:
    if path.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
    return pd.read_csv(path)
