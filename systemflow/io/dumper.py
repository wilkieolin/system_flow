"""
Copyright 2025, UChicago Argonne LLC.
Please refer to 'license' in the root directory for details and disclosures.

Serialize a runtime graph back to a declarative model document.

``dump_model`` is the inverse of ``load_model``. It is best-effort: values that
were built from a spec (scalars, lists, estimators, registered objects) round-trip
exactly; values that cannot be recovered from a live Python object -- most
notably anonymous lambdas that are not the identity -- are emitted as an
``$unresolved`` marker and reported in the returned warnings so nothing is
silently dropped.
"""

import json

import numpy as np

from systemflow.io import registry
from systemflow.io.estimators import Estimator

# Known constructor arguments for registered objects, so that objects built with
# non-default arguments round-trip. Extend as needed for new classifiers etc.
_OBJECT_ARGS = {
    "GaussianClassifier": ("skill", "varscale"),
    "L1TClassifier": ("skill_boost", "n_samples"),
    "HLTClassifier": ("skill_boost", "n_samples"),
}


class _Warnings:
    def __init__(self):
        self.items = []

    def add(self, msg):
        self.items.append(msg)


def dump_model(graph_or_map, name: str = None, with_warnings: bool = False):
    """
    Convert an ExecutionGraph (or ``{name: ExecutionGraph}``) to a model dict.

    Args:
        graph_or_map: An ExecutionGraph, or a mapping of name -> ExecutionGraph.
        name: Optional document name (defaults to the graph's name).
        with_warnings: If True, return ``(doc, warnings_list)``.

    Returns:
        A JSON/YAML-serializable dict, or ``(dict, list[str])``.
    """
    warns = _Warnings()

    if isinstance(graph_or_map, dict):
        graphs = list(graph_or_map.values())
        doc_name = name or "SystemFlow model"
    else:
        graphs = [graph_or_map]
        doc_name = name or getattr(graph_or_map, "name", "SystemFlow model")

    doc = {
        "schema_version": "1.0",
        "name": doc_name,
        "graphs": [_dump_graph(g, warns) for g in graphs],
    }

    if with_warnings:
        return doc, warns.items
    return doc


def _dump_graph(graph, warns) -> dict:
    return {
        "name": graph.name,
        "nodes": [_dump_node(n, warns) for n in graph.nodes],
        "links": [_dump_link(l, warns) for l in graph.links],
        "metrics": [_dump_type(m, warns) for m in graph.metrics],
    }


def _dump_node(node, warns) -> dict:
    out = {
        "name": node.name,
        "mutations": [_dump_type(m, warns) for m in node.mutations],
        "parameters": {k: _dump_value(v, f"{node.name}.{k}", warns)
                       for k, v in node.parameters.items()},
    }
    # Only emit merge if it is not the default OverwriteMerge.
    merge_name = registry.name_for(node.merge)
    if merge_name and merge_name != "OverwriteMerge":
        out["merge"] = {"type": merge_name}
    return out


def _dump_link(link, warns) -> dict:
    out = {"name": link.name, "tx": link.tx, "rx": link.rx}
    transport_name = registry.name_for(link.transport_op)
    if transport_name and transport_name != "DummyTransport":
        out["transport"] = {"type": transport_name}
    if link.parameters:
        out["parameters"] = {k: _dump_value(v, f"{link.name}.{k}", warns)
                             for k, v in link.parameters.items()}
    return out


def _dump_type(obj, warns) -> dict:
    """Serialize a structural object (mutation/metric/merge/transport)."""
    name = registry.name_for(obj)
    if name is None:
        warns.add(f"Unregistered type {type(obj).__name__!r} could not be named; "
                  f"register it to make the model reloadable.")
        return {"type": type(obj).__name__}
    spec = {"type": name}
    args = _object_args(name, obj)
    if args:
        spec["args"] = args
    return spec


def _dump_value(value, where: str, warns):
    """Serialize a single parameter value to a spec or literal."""
    # numpy scalars -> python scalars
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_dump_value(v, where, warns) for v in value]

    # Estimators know how to describe themselves.
    if isinstance(value, Estimator):
        return value.provenance()

    # Registered objects (e.g. classifiers) -> $type reference.
    name = registry.name_for(value)
    if name is not None:
        spec = {"$type": name}
        args = _object_args(name, value)
        if args:
            spec["args"] = args
        return spec

    # Callables: recover the common identity default heuristically.
    if callable(value):
        if _is_identity(value):
            return {"$fn": "identity"}
        warns.add(f"{where}: could not serialize callable {value!r}; emitted as "
                  f"$unresolved. Use a $fn or $estimator spec to make it reload.")
        return {"$unresolved": repr(value)}

    # Fallback: plain mappings resolve value-wise.
    if isinstance(value, dict):
        return {k: _dump_value(v, where, warns) for k, v in value.items()}

    warns.add(f"{where}: value of type {type(value).__name__} is not "
              f"serializable; emitted as $unresolved.")
    return {"$unresolved": repr(value)}


def _object_args(name: str, obj) -> dict:
    """Best-effort recovery of constructor args from a live object."""
    args = {}
    for attr in _OBJECT_ARGS.get(name, ()):
        if hasattr(obj, attr):
            args[attr] = _plain(getattr(obj, attr))
    return args


def _plain(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _is_identity(fn) -> bool:
    """Probe whether a callable behaves like the identity on numeric input."""
    try:
        return all(fn(x) == x for x in (1, 2.0, 3.5, 10))
    except Exception:
        return False


def save_model(graph_or_map, path: str, name: str = None) -> list:
    """
    Dump a model to a ``.yaml``/``.yml``/``.json`` file.

    Returns the list of serialization warnings (empty if the model round-trips
    cleanly).
    """
    doc, warns = dump_model(graph_or_map, name=name, with_warnings=True)
    if path.endswith(".json"):
        with open(path, "w") as f:
            json.dump(doc, f, indent=2)
    else:
        import yaml
        with open(path, "w") as f:
            yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=False)
    return warns
