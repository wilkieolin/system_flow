"""
Copyright 2025, UChicago Argonne LLC.
Please refer to 'license' in the root directory for details and disclosures.

Typed-reference resolution for parameter values in a model document.

Component/link parameters mostly hold plain scalars and lists, which pass
through unchanged. But some hold values that cannot be written literally in
YAML/JSON:

  * callables  -- e.g. ``"complexity (fn)"`` (default ``lambda x: x``)
  * objects    -- e.g. ``"classifier (obj)"`` (an L1TClassifier instance)

A value is treated as a *typed reference* when it is a dict carrying exactly one
reserved ``$``-prefixed tag:

  {"$type": "L1TClassifier", "args": {...}}    -> construct a registered object
  {"$fn": "identity"}                          -> a named simple callable
  {"$fn": "polynomial", "coef": [c0, c1, ...]} -> callable from coefficients
  {"$estimator": "polynomial", "data": ...}    -> fit an Estimator from data
  {"$ref": "anchor.name"}                      -> reuse a value defined elsewhere

Anything else (scalar, list, or a dict with no ``$`` tag) is returned as-is,
with list/dict contents resolved recursively so refs can nest inside ``args``.
"""

import os
import numpy as np

from systemflow.io import registry

# Reserved keys that mark a dict as a typed reference rather than plain data.
_TAGS = ("$type", "$fn", "$estimator", "$ref", "$data")


class ResolveContext:
    """Carries state needed while resolving references in one document."""

    def __init__(self, base_dir: str = ".", anchors: dict = None):
        # Directory that relative data-file paths resolve against (the folder
        # containing the model file).
        self.base_dir = base_dir
        # Named values usable via {"$ref": name}.
        self.anchors = dict(anchors or {})

    def path(self, p: str) -> str:
        """Resolve a possibly-relative path against the document's base dir."""
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.base_dir, p))


def is_reference(value) -> bool:
    """True if ``value`` is a dict carrying a reserved typed-reference tag."""
    return isinstance(value, dict) and any(tag in value for tag in _TAGS)


def resolve_value(value, ctx: ResolveContext):
    """
    Recursively resolve a parameter value into a runtime Python value.

    Scalars pass through. Lists resolve element-wise. Plain dicts resolve
    value-wise. Reference dicts dispatch on their ``$`` tag.
    """
    if isinstance(value, list):
        return [resolve_value(v, ctx) for v in value]

    if isinstance(value, dict):
        tags = [t for t in _TAGS if t in value]
        if len(tags) > 1:
            raise ValueError(
                f"Value carries multiple reference tags {tags}; use exactly one."
            )
        if not tags:
            # Plain mapping -- resolve its values but keep it a dict.
            return {k: resolve_value(v, ctx) for k, v in value.items()}
        return _resolve_reference(tags[0], value, ctx)

    return value


def resolve_args(args, ctx: ResolveContext) -> dict:
    """Resolve a mapping of constructor kwargs (each value may be a reference)."""
    if args is None:
        return {}
    if not isinstance(args, dict):
        raise TypeError(f"'args' must be a mapping, got {type(args).__name__}.")
    return {k: resolve_value(v, ctx) for k, v in args.items()}


def _resolve_reference(tag: str, value: dict, ctx: ResolveContext):
    if tag == "$ref":
        name = value["$ref"]
        if name not in ctx.anchors:
            raise KeyError(f"Unknown $ref {name!r}. Define it under 'anchors'.")
        return ctx.anchors[name]

    if tag == "$type":
        cls = registry.get(value["$type"])
        return cls(**resolve_args(value.get("args"), ctx))

    if tag == "$fn":
        return _make_function(value, ctx)

    if tag == "$estimator":
        # Estimators (Phase 2) turn empirical data into a callable/object while
        # retaining provenance. Imported lazily so Phase 1 has no hard dep.
        from systemflow.io import estimators
        return estimators.from_spec(value, ctx)

    if tag == "$data":
        from systemflow.io import estimators
        return estimators.load_data(value, ctx)

    raise ValueError(f"Unhandled reference tag {tag!r}.")


def _make_function(spec: dict, ctx: ResolveContext):
    """
    Build a simple named callable from a ``$fn`` spec.

    Supported kinds cover the common analytic complexity/scaling functions used
    as component parameters. For empirical/data-driven callables use
    ``$estimator`` instead.
    """
    kind = spec["$fn"]

    if kind == "identity":
        return lambda x: x

    if kind == "constant":
        c = spec["value"]
        return lambda x, _c=c: _c

    if kind == "linear":
        # y = slope * x + intercept
        slope = spec.get("slope", 1.0)
        intercept = spec.get("intercept", 0.0)
        return lambda x, _s=slope, _b=intercept: _s * x + _b

    if kind == "power":
        # y = a * x**b
        a = spec.get("a", 1.0)
        b = spec.get("b", 1.0)
        return lambda x, _a=a, _b=b: _a * np.power(x, _b)

    if kind == "polynomial":
        # coef lowest-order first: y = c0 + c1*x + c2*x**2 + ...
        coef = np.asarray(spec["coef"], dtype=float)
        return lambda x, _c=coef: np.polynomial.polynomial.polyval(x, _c)

    raise ValueError(
        f"Unknown $fn kind {kind!r}. "
        f"Expected one of: identity, constant, linear, power, polynomial."
    )
