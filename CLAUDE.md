# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Summary

SystemFlow is a Python framework for modeling scientific data processing systems as DAGs. It evaluates trade-offs in power, throughput, classification accuracy, and latency. Two active domain applications: HEP (particle physics triggers/readout) and XRS (x-ray scattering beamlines).

For detailed architecture and code examples, see [AGENTS.md](AGENTS.md).

## Setup & Environment

```bash
conda env create -f environment.yml
conda activate systemflow
pip install -e .
```

No test suite or linter is configured. Validation is done via notebooks.

## Architecture at a Glance

The core framework lives in `systemflow/node.py` with supporting types in `auxtypes.py` and `merges.py`. Generic (domain-agnostic) mutations and metrics live in `systemflow/mutations.py` and `systemflow/metrics.py`:

```
System → ExecutionGraph → Component → Mutate → Message
                        → Link (with Transport)
                        → Metric
```

- **Message**: namedtuple with `fields` (sample-varying) and `properties` (metadata). Key naming convention: `"name (unit)"` (e.g., `"power (W)"`, `"sample data (B)"`).
- **Mutate**: Abstract transformation. Declares required inputs/outputs via `VarCollection`. Implement `transform()`.
- **Component**: DAG node hosting mutations. Has immutable `parameters` and mutable `properties` (set during execution).
- **Link/Transport**: DAG edges. Transport computes link-level effects (e.g., communication power).
- **ExecutionGraph**: DAG orchestrator. Calling `graph()` returns a **new** graph with results — the original is unchanged.
- **Metric**: Computes derived values from executed graph state.
- **System**: Orchestrates multiple ExecutionGraphs with feedback loops.

### HEP Domain (`systemflow/hep/`)

Builds on the core framework with CMS-specific mutations, metrics, and a spreadsheet-based graph loader:
- `hep_graph_from_spreadsheet()` builds a complete ExecutionGraph from an Excel config
- `hep_with_updated_parameters()` creates parameter variants with auto-recomputed detector ratios

### XRS Domain (`systemflow/xrs.py`)

X-ray scattering mutations for ptychography/BCDI beamline models: `PositionSample`, `FlatFieldCorrection`, `MaskCorrection`, `PhaseReconstruction2D`, `PhaseReconstruction3D`. These are typically composed into multiple ExecutionGraphs orchestrated by a `System` with feedback loops (see `XRS/ptychography.ipynb`).

### Model Definition Standard (`systemflow/io/`)

Declarative YAML/JSON standard for instantiating, running, and calibrating models from a file so other packages can drive SystemFlow without building objects by hand:
- `load_model(path)` → runtime `ExecutionGraph` (identical to hand-built); `dump_model(graph)` → document (best-effort round-trip).
- `Model` facade (`Model.from_file(...).run()`) returns JSON-serializable results; `systemflow.cli` exposes `run`/`validate`/`dump`/`calibrate`.
- **Registry** (`registry.py`) maps `type:` names ↔ classes; register custom classes with `@register`.
- **References** in parameter values use `$`-tags: `$type` (object), `$fn` (analytic callable), `$estimator` (empirical fit with provenance), `$data`, `$ref`.
- **Empirical data**: `estimators.py` fits callables from measured curves (retaining provenance); `calibrate.py` refines free parameters against observed measurements.
- Full details in `docs/model_spec.md`.

### v1.0 Legacy (`systemflow/graph.py`)

Procedural API using flat networkx DiGraphs. Being replaced by the v2.0 framework above. Do not extend.

## Critical Pitfalls

1. **Link results go to `link.parameters`, not `link.properties`.** After execution, transport outputs are merged into `parameters`. Metrics reading link power must use `link.parameters["power (W)"]`.

2. **Use `hep_with_updated_parameters` for HEP graphs**, not `with_updated_parameters` directly. It auto-recomputes `"global ratio (1)"` on detectors when reduction ratios change.

3. **Classifier data paths are CWD-relative.** `L1TClassifier`/`HLTClassifier` search for data in `CWD/HEP/l1t_data` then `CWD/l1t_data`. Notebooks can run from either the project root or the `HEP/` directory.

4. **Stochastic classifiers.** L1T/HLT use 50k samples internally — expect 1-5% variation between runs.

5. **Immutable execution model.** `graph()` and `with_updated_parameters()` return new objects. Never expect in-place mutation.

6. **Metric reconstruction.** `with_updated_parameters` recreates metrics via `metric.__class__()` (no-arg constructor). Metrics with constructor args (e.g., `ScaledPower(target_year=2032)`) will lose them.

7. **Single root node required.** ExecutionGraph assumes exactly one terminal node.

8. **Model documents — structural `type:` vs. `$`-tagged values.** In `systemflow/io` YAML/JSON, structural positions (mutations, merge, transport, metrics) name a class with a plain `type:` key; parameter *values* that are callables/objects use a single `$`-tag (`$type`/`$fn`/`$estimator`/`$data`/`$ref`). The loader patches PyYAML's float resolver, so `40e6`/`1e-11` parse as floats. `dump_model` cannot recover anonymous non-identity lambdas — it emits `{$unresolved: ...}` with a warning; define such callables via `$fn`/`$estimator`.

## Key Entry Points

- `examples/test_system.ipynb` — minimal tutorial for core framework
- `HEP/results_table_v2.ipynb` — comprehensive HEP analysis example
- `XRS/ptychography.ipynb` — System-level multi-graph example with feedback loops
- `docs/systemflow_v2_primitives.md` — detailed primitive documentation
- `docs/model_spec.md` — declarative model definition standard (`systemflow.io`)
- `examples/hep_mini.yaml`, `examples/hep_estimator.yaml` — worked model documents
