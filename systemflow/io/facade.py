"""
Copyright 2025, UChicago Argonne LLC.
Please refer to 'license' in the root directory for details and disclosures.

A thin, stable facade for driving SystemFlow models from other packages.

The goal is that a caller never has to touch ``Component`` / ``ExecutionGraph``
internals: they load a model file, run it, and get plain JSON-serializable
dictionaries back. This is the in-process Python boundary; :mod:`systemflow.cli`
wraps the same facade for language-agnostic use.

    from systemflow.io import Model

    model = Model.from_file("model.yaml")
    results = model.run()                     # dict of metrics/properties/output
    tuned  = model.update({"L1T": {"reduction ratio (1)": 0.02}})
    model.save("model.out.yaml")
"""

import json

import numpy as np

from systemflow.io.loader import load_model, load_document
from systemflow.io import schema


def to_jsonable(value):
    """Best-effort conversion of a value into JSON-serializable form."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    # Callables, classifier objects, etc. are runtime state, not results;
    # represent them by type so the payload stays JSON-clean.
    return f"<{type(value).__name__}>"


class Model:
    """A loaded SystemFlow model: one or more named ExecutionGraphs."""

    def __init__(self, graphs: dict, name: str = "SystemFlow model"):
        # graphs: {graph_name: ExecutionGraph}
        self.graphs = graphs
        self.name = name

    # ---- construction -----------------------------------------------------

    @classmethod
    def from_file(cls, path: str) -> "Model":
        graphs = load_model(path, return_dict=True)
        raw, _ = load_document(path)
        return cls(graphs, name=raw.get("name", "SystemFlow model"))

    @classmethod
    def from_dict(cls, doc: dict) -> "Model":
        graphs = load_model(doc, return_dict=True)
        return cls(graphs, name=doc.get("name", "SystemFlow model"))

    @classmethod
    def from_graph(cls, graph, name: str = None) -> "Model":
        return cls({graph.name: graph}, name=name or graph.name)

    # ---- access -----------------------------------------------------------

    @property
    def is_single(self) -> bool:
        return len(self.graphs) == 1

    def graph(self, name: str = None):
        """Return an underlying ExecutionGraph (the only one, or one by name)."""
        if name is not None:
            return self.graphs[name]
        if not self.is_single:
            raise ValueError(
                f"Model has multiple graphs {list(self.graphs)}; specify one by name."
            )
        return next(iter(self.graphs.values()))

    # ---- execution --------------------------------------------------------

    def run(self, verbose: bool = False) -> dict:
        """
        Execute the model and return JSON-serializable results.

        For a single-graph model, returns that graph's result dict. For a
        multi-graph model, returns ``{graph_name: result_dict}``. Each result
        contains ``metrics``, per-node ``properties``, and the root ``output``
        message (fields + properties).
        """
        results = {name: self._run_graph(g, verbose) for name, g in self.graphs.items()}
        return next(iter(results.values())) if self.is_single else results

    @staticmethod
    def _run_graph(graph, verbose: bool) -> dict:
        executed = graph(verbose=verbose)
        out_msg = executed.get_output_msg()
        return {
            "graph": executed.name,
            "metrics": to_jsonable(getattr(executed, "metric_values", {})),
            "properties": to_jsonable(executed.get_all_node_properties()),
            "output": {
                "fields": to_jsonable(out_msg.fields) if out_msg else {},
                "properties": to_jsonable(out_msg.properties) if out_msg else {},
            },
        }

    # ---- transformation ---------------------------------------------------

    def update(self, new_parameters_map: dict, graph: str = None) -> "Model":
        """
        Return a new Model with updated component parameters.

        For HEP graphs, detector ``global ratio (1)`` values are auto-recomputed
        when processor reduction ratios change (matching
        ``hep_with_updated_parameters``).
        """
        target = self.graph(graph)
        updated = self._apply_update(target, new_parameters_map)
        new_graphs = dict(self.graphs)
        new_graphs[updated.name] = updated
        return Model(new_graphs, name=self.name)

    @staticmethod
    def _apply_update(target, new_parameters_map):
        # Auto-use the HEP-aware update when the graph looks like a HEP graph and
        # a reduction ratio changed (keeps detector global ratios consistent).
        changes_ratio = any(
            "reduction ratio (1)" in p for p in new_parameters_map.values()
        )
        has_global_ratio = any(
            "global ratio (1)" in n.parameters for n in target.nodes
        )
        if changes_ratio and has_global_ratio:
            try:
                from systemflow.hep.utils import hep_with_updated_parameters
                return hep_with_updated_parameters(target, new_parameters_map)
            except Exception:
                pass
        return target.with_updated_parameters(new_parameters_map)

    # ---- serialization ----------------------------------------------------

    def to_dict(self, with_warnings: bool = False):
        from systemflow.io.dumper import dump_model
        payload = self.graphs if not self.is_single else self.graph()
        return dump_model(payload, name=self.name, with_warnings=with_warnings)

    def save(self, path: str) -> list:
        from systemflow.io.dumper import save_model
        payload = self.graphs if not self.is_single else self.graph()
        return save_model(payload, path, name=self.name)
