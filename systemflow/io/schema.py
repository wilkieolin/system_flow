"""
Copyright 2025, UChicago Argonne LLC.
Please refer to 'license' in the root directory for details and disclosures.

Schema for the SystemFlow model definition standard.

A model document is a plain mapping (parsed from YAML or JSON) with this shape::

    schema_version: "1.0"
    name: My System
    anchors:            # optional: reusable values referenced via {"$ref": ...}
      identity: {"$fn": identity}
    graphs:
      - name: main
        nodes:
          - name: Detector
            mutations: [{type: HEPDetector}]
            merge: {type: OverwriteMerge}          # optional
            parameters:
              "sample data (B)": 40000
              "complexity (fn)": {"$fn": identity}
        links:
          - name: "Detector -> L1T"
            tx: Detector
            rx: L1T
            transport: {type: HEPLinkTransport}    # optional (defaults to a plain link)
            parameters: {"link efficiency (J/bit)": 1.0e-11}
        metrics: [{type: Productivity}]
    system:             # optional, deferred: multi-graph orchestration
      strategy: <registered name>
      args: {...}

This module only validates *structure* and normalizes the document into
dataclasses. Semantic validation (are all required parameters present?) happens
during construction in :mod:`systemflow.io.loader`, which reuses the framework's
own RequirementChecker via Component construction.
"""

from dataclasses import dataclass, field
from typing import Optional

SCHEMA_VERSION = "1.0"

# Structural specs describe *which class* fills a position plus its constructor
# args; they always use the plain ``type`` key (a typed object is expected
# there). Parameter *values* use ``$``-tagged references instead -- see refs.py.
TypeSpec = dict  # {"type": <name>, "args": {...}}


@dataclass
class NodeSpec:
    name: str
    mutations: list  # list[TypeSpec]
    parameters: dict = field(default_factory=dict)
    merge: Optional[TypeSpec] = None


@dataclass
class LinkSpec:
    name: str
    tx: str
    rx: str
    transport: Optional[TypeSpec] = None
    parameters: dict = field(default_factory=dict)


@dataclass
class GraphSpec:
    name: str
    nodes: list  # list[NodeSpec]
    links: list  # list[LinkSpec]
    metrics: list = field(default_factory=list)  # list[TypeSpec]


@dataclass
class ModelDoc:
    name: str
    graphs: list  # list[GraphSpec]
    schema_version: str = SCHEMA_VERSION
    anchors: dict = field(default_factory=dict)
    system: Optional[dict] = None


class SchemaError(ValueError):
    """Raised when a model document is structurally invalid."""


def _require(mapping: dict, key: str, where: str):
    if not isinstance(mapping, dict):
        raise SchemaError(f"{where} must be a mapping, got {type(mapping).__name__}.")
    if key not in mapping:
        raise SchemaError(f"{where} is missing required key {key!r}.")
    return mapping[key]


def _check_type_spec(spec, where: str) -> dict:
    if not isinstance(spec, dict) or "type" not in spec:
        raise SchemaError(f"{where} must be a mapping with a 'type' key, got {spec!r}.")
    unknown = set(spec) - {"type", "args"}
    if unknown:
        raise SchemaError(f"{where} has unexpected keys {sorted(unknown)}; allowed: type, args.")
    return spec


def parse_document(doc: dict) -> ModelDoc:
    """Validate and normalize a raw document mapping into a :class:`ModelDoc`."""
    if not isinstance(doc, dict):
        raise SchemaError(f"Model document must be a mapping, got {type(doc).__name__}.")

    version = str(doc.get("schema_version", SCHEMA_VERSION))
    major = version.split(".")[0]
    if major != SCHEMA_VERSION.split(".")[0]:
        raise SchemaError(
            f"Unsupported schema_version {version!r}; this build supports "
            f"{SCHEMA_VERSION!r} (major version {SCHEMA_VERSION.split('.')[0]})."
        )

    name = doc.get("name", "SystemFlow model")
    anchors = doc.get("anchors", {}) or {}
    if not isinstance(anchors, dict):
        raise SchemaError("'anchors' must be a mapping.")

    raw_graphs = _require(doc, "graphs", "Model document")
    if not isinstance(raw_graphs, list) or not raw_graphs:
        raise SchemaError("'graphs' must be a non-empty list.")

    graphs = [_parse_graph(g, i) for i, g in enumerate(raw_graphs)]

    return ModelDoc(
        name=name,
        graphs=graphs,
        schema_version=version,
        anchors=anchors,
        system=doc.get("system"),
    )


def _parse_graph(g: dict, idx: int) -> GraphSpec:
    where = f"graphs[{idx}]"
    gname = g.get("name", f"graph_{idx}")
    raw_nodes = _require(g, "nodes", where)
    if not isinstance(raw_nodes, list) or not raw_nodes:
        raise SchemaError(f"{where}.nodes must be a non-empty list.")

    nodes = [_parse_node(n, f"{where}.nodes[{i}]") for i, n in enumerate(raw_nodes)]

    raw_links = g.get("links", []) or []
    links = [_parse_link(l, f"{where}.links[{i}]") for i, l in enumerate(raw_links)]

    raw_metrics = g.get("metrics", []) or []
    metrics = [_check_type_spec(m, f"{where}.metrics[{i}]") for i, m in enumerate(raw_metrics)]

    node_names = [n.name for n in nodes]
    if len(node_names) != len(set(node_names)):
        raise SchemaError(f"{where} has duplicate node names.")
    for l in links:
        if l.tx not in node_names:
            raise SchemaError(f"{where}: link {l.name!r} tx {l.tx!r} is not a node in this graph.")
        if l.rx not in node_names:
            raise SchemaError(f"{where}: link {l.name!r} rx {l.rx!r} is not a node in this graph.")

    return GraphSpec(name=gname, nodes=nodes, links=links, metrics=metrics)


def _parse_node(n: dict, where: str) -> NodeSpec:
    name = _require(n, "name", where)
    raw_mut = _require(n, "mutations", where)
    if not isinstance(raw_mut, list) or not raw_mut:
        raise SchemaError(f"{where}.mutations must be a non-empty list.")
    mutations = [_check_type_spec(m, f"{where}.mutations[{i}]") for i, m in enumerate(raw_mut)]
    merge = n.get("merge")
    if merge is not None:
        merge = _check_type_spec(merge, f"{where}.merge")
    params = n.get("parameters", {}) or {}
    if not isinstance(params, dict):
        raise SchemaError(f"{where}.parameters must be a mapping.")
    return NodeSpec(name=name, mutations=mutations, parameters=params, merge=merge)


def _parse_link(l: dict, where: str) -> LinkSpec:
    name = _require(l, "name", where)
    tx = _require(l, "tx", where)
    rx = _require(l, "rx", where)
    transport = l.get("transport")
    if transport is not None:
        transport = _check_type_spec(transport, f"{where}.transport")
    params = l.get("parameters", {}) or {}
    if not isinstance(params, dict):
        raise SchemaError(f"{where}.parameters must be a mapping.")
    return LinkSpec(name=name, tx=tx, rx=rx, transport=transport, parameters=params)
