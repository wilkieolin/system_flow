"""
Copyright 2025, UChicago Argonne LLC.
Please refer to 'license' in the root directory for details and disclosures.

Load a declarative model document into runtime SystemFlow objects.

``load_model`` accepts a path to a YAML/JSON file or an already-parsed dict and
returns the constructed graph(s). The objects produced are ordinary
``Component`` / ``Link`` / ``ExecutionGraph`` instances -- identical to what
hand-written construction produces -- so everything downstream (execution,
metrics, ``with_updated_parameters``) works unchanged.
"""

import json
import os
import re

from systemflow.node import (
    Component, Link, DefaultLink, DummyTransport, Transport, Metric, ExecutionGraph,
)
from systemflow.merges import Merge, OverwriteMerge

from systemflow.io import registry, schema
from systemflow.io.refs import ResolveContext, resolve_value, resolve_args


def _make_yaml_loader():
    """
    Return a SafeLoader that correctly parses scientific notation.

    PyYAML's stock resolver requires a sign in the exponent, so ``40.0e6`` and
    ``1e6`` are silently read as strings -- a common footgun for parameter files
    full of physical quantities. This resolver matches unsigned exponents and
    integer mantissas too, so ``1e-11``, ``40.0e6`` and ``4e7`` all become floats.
    """
    import yaml

    class SystemFlowYAMLLoader(yaml.SafeLoader):
        pass

    float_re = re.compile(
        r"""^(?:
             [-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
            |[-+]?\.[0-9][0-9_]*(?:[eE][-+]?[0-9]+)?
            |[-+]?[0-9][0-9_]*(?:[eE][-+]?[0-9]+)
            |[-+]?\.(?:inf|Inf|INF)
            |\.(?:nan|NaN|NAN))$""",
        re.X,
    )
    SystemFlowYAMLLoader.add_implicit_resolver(
        "tag:yaml.org,2002:float", float_re, list("-+0123456789.")
    )
    return SystemFlowYAMLLoader


def _yaml_load(text: str):
    import yaml
    return yaml.load(text, Loader=_make_yaml_loader())


def load_document(source) -> dict:
    """
    Return a raw document mapping and its base directory from a path or dict.

    Returns:
        tuple(doc: dict, base_dir: str)
    """
    if isinstance(source, dict):
        return source, os.getcwd()

    path = str(source)
    base_dir = os.path.dirname(os.path.abspath(path))
    with open(path, "r") as f:
        text = f.read()

    if path.endswith((".yaml", ".yml")):
        doc = _yaml_load(text)
    elif path.endswith(".json"):
        doc = json.loads(text)
    else:
        # Try YAML first (a superset of JSON), fall back to JSON.
        try:
            doc = _yaml_load(text)
        except Exception:
            doc = json.loads(text)
    return doc, base_dir


def load_model(source, return_dict: bool = False):
    """
    Build model objects from a YAML/JSON file path or a parsed dict.

    Args:
        source: Path to a ``.yaml``/``.yml``/``.json`` file, or a dict.
        return_dict: If True, always return ``{graph_name: ExecutionGraph}``.
                     If False (default), a single-graph model returns just that
                     ExecutionGraph for convenience.

    Returns:
        ExecutionGraph, or dict[str, ExecutionGraph] for multi-graph documents.
    """
    raw, base_dir = load_document(source)
    doc = schema.parse_document(raw)

    ctx = _build_context(doc, base_dir)

    graphs = {g.name: _build_graph(g, ctx) for g in doc.graphs}

    if doc.system is not None:
        # Multi-graph System orchestration is a designed-for extension; for now
        # surface a clear message rather than silently ignoring it.
        raise NotImplementedError(
            "Declarative 'system:' orchestration is not implemented yet. "
            "Load the graphs individually and wire the System in Python."
        )

    if not return_dict and len(graphs) == 1:
        return next(iter(graphs.values()))
    return graphs


def _build_context(doc: schema.ModelDoc, base_dir: str) -> ResolveContext:
    """Resolve document-level anchors so parameter values can $ref them."""
    ctx = ResolveContext(base_dir=base_dir, anchors={})
    for key, value in doc.anchors.items():
        # Later anchors may reference earlier ones.
        ctx.anchors[key] = resolve_value(value, ctx)
    return ctx


def _build_type(spec: dict, expected_base, ctx: ResolveContext):
    """Instantiate a class named by a structural ``type`` spec."""
    cls = registry.get(spec["type"], expected_base=expected_base)
    return cls(**resolve_args(spec.get("args"), ctx))


def _build_graph(g: schema.GraphSpec, ctx: ResolveContext) -> ExecutionGraph:
    nodes = [_build_component(n, ctx) for n in g.nodes]
    links = [_build_link(l, ctx) for l in g.links]
    metrics = [_build_type(m, Metric, ctx) for m in g.metrics]
    return ExecutionGraph(name=g.name, nodes=nodes, links=links, metrics=metrics)


def _build_component(n: schema.NodeSpec, ctx: ResolveContext) -> Component:
    mutations = [_build_type(m, None, ctx) for m in n.mutations]
    parameters = {k: resolve_value(v, ctx) for k, v in n.parameters.items()}
    merge = _build_type(n.merge, Merge, ctx) if n.merge is not None else OverwriteMerge()
    try:
        return Component(name=n.name, mutations=mutations, parameters=parameters, merge=merge)
    except AssertionError as e:
        # Component asserts that every parameter required by its mutations is
        # present; turn that into an actionable message tied to the node.
        raise schema.SchemaError(
            f"Node {n.name!r} is missing a required parameter: {e}"
        ) from e


def _build_link(l: schema.LinkSpec, ctx: ResolveContext) -> Link:
    parameters = {k: resolve_value(v, ctx) for k, v in l.parameters.items()}
    if l.transport is None:
        if parameters:
            # A plain link that still carries parameters: use a DummyTransport
            # so nothing is computed but the parameters are preserved.
            return Link(l.name, l.tx, l.rx, DummyTransport(), parameters)
        return DefaultLink(l.name, l.tx, l.rx)
    transport = _build_type(l.transport, Transport, ctx)
    return Link(l.name, l.tx, l.rx, transport, parameters)
