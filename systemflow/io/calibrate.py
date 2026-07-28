"""
Copyright 2025, UChicago Argonne LLC.
Please refer to 'license' in the root directory for details and disclosures.

Calibrate a model against empirical measurements.

Build-time estimators (:mod:`systemflow.io.estimators`) turn measured curves
*into* parameters. Calibration is the complementary, inverse step: given a set of
*observed outputs* (measured power, latency, throughput, ...), adjust a declared
set of free parameters so the model's predictions match the observations. This
"refines our estimates" once real measurements of a running system exist.

The optimizer varies the free parameters within their bounds to minimize a
weighted, scale-normalized residual between predicted and observed values. It
reuses the framework's immutable update path (``Model.update`` ->
``with_updated_parameters`` / ``hep_with_updated_parameters``), so calibration
never mutates the input model. Stochastic classifiers (Pitfall #4) are handled by
averaging ``n_runs`` executions inside the objective.

Example measurement spec (also the JSON the CLI ``calibrate`` reads)::

    {
      "free_parameters": [
        {"node": "L1T", "key": "op efficiency (J/op)", "bounds": [1e-13, 1e-11]}
      ],
      "measurements": [
        {"metric": "total power (W)", "value": 1.0e5, "weight": 1.0}
      ],
      "n_runs": 3
    }
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class CalibrationResult:
    model: "object"          # a systemflow.io.Model with refined parameters
    report: dict             # success, cost, fitted params, per-target residuals


def calibrate(model, measurements, free_parameters, n_runs: int = 1,
              method: str = "L-BFGS-B", graph: str = None) -> CalibrationResult:
    """
    Refine ``free_parameters`` of ``model`` to match ``measurements``.

    Args:
        model: A ``systemflow.io.Model``.
        measurements: List of target dicts. Each has a numeric ``value`` and
            either ``metric`` (a metric key) or both ``node`` and ``property``.
            Optional ``weight`` (default 1.0) and ``scale`` (default: |value| or
            1.0) control the residual normalization.
        free_parameters: List of dicts, each ``{node, key, bounds:[lo,hi]}`` with
            an optional ``init`` (defaults to the model's current value).
        n_runs: Executions to average per objective evaluation (stochastic models).
        method: A bounded ``scipy.optimize.minimize`` method.
        graph: Graph name for multi-graph models (defaults to the single graph).

    Returns:
        CalibrationResult with the refined model and a report.
    """
    from scipy.optimize import minimize

    target = model.graph(graph)
    specs = [_normalize_free(fp, target) for fp in free_parameters]
    x0 = np.array([s["init"] for s in specs], dtype=float)
    lo = np.array([s["bounds"][0] for s in specs], dtype=float)
    hi = np.array([s["bounds"][1] for s in specs], dtype=float)

    # Optimize in a normalized space (each parameter scaled by its initial
    # magnitude) so parameters spanning many orders of magnitude are comparable.
    scale = np.where(np.abs(x0) > 0, np.abs(x0), 1.0)

    def to_real(z):
        return np.clip(z * scale, lo, hi)

    def residuals_for(x):
        candidate = model.update(_param_map(specs, x), graph=graph)
        result = _averaged_run(candidate, n_runs, graph)
        res = []
        for m in measurements:
            pred = _extract(result, m)
            obs = float(m["value"])
            s = float(m.get("scale", abs(obs) if obs != 0 else 1.0))
            w = float(m.get("weight", 1.0))
            res.append(w * (pred - obs) / s)
        return np.array(res), candidate, result

    def objective(z):
        res, _, _ = residuals_for(to_real(z))
        return float(np.sum(res ** 2))

    initial_cost = objective(x0 / scale)
    opt = minimize(
        objective, x0 / scale, method=method,
        bounds=list(zip(lo / scale, hi / scale)),
    )
    x_final = to_real(opt.x)

    final_res, final_model, final_result = residuals_for(x_final)

    report = {
        "success": bool(opt.success),
        "message": str(getattr(opt, "message", "")),
        "initial_cost": initial_cost,
        "final_cost": float(np.sum(final_res ** 2)),
        "iterations": int(getattr(opt, "nit", 0)),
        "parameters": _param_map(specs, x_final),
        "targets": [
            {
                **({"metric": m["metric"]} if "metric" in m
                   else {"node": m["node"], "property": m["property"]}),
                "observed": float(m["value"]),
                "predicted": _extract(final_result, m),
                "residual": float(final_res[i]),
            }
            for i, m in enumerate(measurements)
        ],
    }
    return CalibrationResult(model=final_model, report=report)


def _normalize_free(fp: dict, graph) -> dict:
    node = fp["node"]
    key = fp["key"]
    if "bounds" not in fp:
        raise ValueError(f"Free parameter {node}/{key} needs 'bounds': [lo, hi].")
    init = fp.get("init")
    if init is None:
        try:
            init = float(graph.get_node(node).parameters[key])
        except Exception as e:
            raise ValueError(
                f"Cannot read current value for {node}/{key}; provide 'init'."
            ) from e
    return {"node": node, "key": key, "bounds": list(fp["bounds"]), "init": float(init)}


def _param_map(specs, x) -> dict:
    """Group flat parameter vector back into a per-node update map."""
    out = {}
    for spec, value in zip(specs, x):
        out.setdefault(spec["node"], {})[spec["key"]] = float(value)
    return out


def _averaged_run(model, n_runs: int, graph) -> dict:
    if n_runs <= 1:
        return _single_result(model, graph)
    runs = [_single_result(model, graph) for _ in range(n_runs)]
    return _average_results(runs)


def _single_result(model, graph) -> dict:
    res = model.run()
    # Model.run returns a single result for single-graph models, else a map.
    if graph is not None and "metrics" not in res:
        return res[graph]
    if "metrics" not in res:
        # Multi-graph without a name: use the first graph.
        return next(iter(res.values()))
    return res


def _average_results(runs: list) -> dict:
    """Average numeric metric/property values across repeated runs."""
    base = runs[0]

    def avg(path_getter):
        vals = [path_getter(r) for r in runs]
        numeric = [v for v in vals if isinstance(v, (int, float))]
        return float(np.mean(numeric)) if len(numeric) == len(vals) else vals[0]

    merged = {"metrics": {}, "properties": {}, "output": base.get("output", {})}
    for k in base.get("metrics", {}):
        merged["metrics"][k] = avg(lambda r, _k=k: r["metrics"].get(_k))
    for node, props in base.get("properties", {}).items():
        merged["properties"][node] = {}
        for k in props:
            merged["properties"][node][k] = avg(
                lambda r, _n=node, _k=k: r["properties"].get(_n, {}).get(_k)
            )
    return merged


def _extract(result: dict, target: dict) -> float:
    """Pull the predicted value for a measurement target from a run result."""
    if "metric" in target:
        val = result.get("metrics", {}).get(target["metric"])
        if val is None:
            raise KeyError(
                f"Metric {target['metric']!r} not found in run results. "
                f"Available: {sorted(result.get('metrics', {}))}"
            )
        return float(val)
    node = target["node"]
    prop = target["property"]
    node_props = result.get("properties", {}).get(node)
    if node_props is None or prop not in node_props:
        raise KeyError(f"Property {prop!r} on node {node!r} not found in run results.")
    return float(node_props[prop])
