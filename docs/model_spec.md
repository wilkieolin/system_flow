# SystemFlow Model Definition Standard (v1.0)

A declarative format for defining, sharing, running, and calibrating SystemFlow
models from a file — so other packages can drive SystemFlow without building
`Component`/`ExecutionGraph` objects in Python.

The standard lives in the `systemflow.io` subpackage:

| Piece | Module | Purpose |
|-------|--------|---------|
| Registry | `systemflow.io.registry` | Maps `type:` names ↔ framework classes |
| References | `systemflow.io.refs` | Resolves `$`-tagged parameter values |
| Schema | `systemflow.io.schema` | Validates/normalizes the document |
| Loader | `systemflow.io.loader` | Builds runtime graph objects |
| Dumper | `systemflow.io.dumper` | Serializes a graph back to a document |
| Estimators | `systemflow.io.estimators` | Empirical data → parameters (with provenance) |
| Calibration | `systemflow.io.calibrate` | Refine parameters against measurements |
| Facade | `systemflow.io.facade` (`Model`) | JSON-in/JSON-out API |
| CLI | `systemflow.cli` | `systemflow run/validate/dump/calibrate` |

## Quick start

```python
from systemflow.io import Model

model = Model.from_file("model.yaml")
results = model.run()                 # JSON-serializable: metrics, properties, output
tuned  = model.update({"L1T": {"reduction ratio (1)": 0.02}})
model.save("model.out.json")
```

```bash
systemflow validate model.yaml
systemflow run model.yaml -o results.json
systemflow dump model.yaml -o normalized.yaml          # round-trip / normalize
systemflow calibrate model.yaml measurements.json -o tuned.yaml
```

## Document structure

A model document is YAML or JSON with the same schema (YAML for authoring, JSON
for machine interchange). Scientific notation like `40e6` and `1e-11` is parsed
correctly (the default PyYAML resolver is patched).

```yaml
schema_version: "1.0"
name: My System

anchors:                       # optional reusable values, referenced with $ref
  identity: {$fn: identity}

graphs:
  - name: main
    nodes:
      - name: Detector
        mutations: [{type: HEPDetector}]      # structural type refs use `type:`
        merge: {type: OverwriteMerge}         # optional (default OverwriteMerge)
        parameters:
          "sample data (B)": 40000            # keys follow "name (unit)" convention
          "sample rate (Hz)": 40e6
          "complexity (fn)": {$ref: identity} # parameter values use $-tags
    links:
      - name: "Detector -> L1T"
        tx: Detector
        rx: L1T
        transport: {type: HEPLinkTransport}   # optional (default: plain link)
        parameters: {"link efficiency (J/bit)": 1e-11}
    metrics: [{type: SystemPower}, {type: Productivity}]

# system:                      # multi-graph orchestration (parsed but not yet built)
```

### Structural types vs. parameter values

Two distinct positions, two conventions:

- **Structural positions** (`mutations`, `merge`, `transport`, `metrics`) always
  name a class, so they use a plain `type:` key with optional `args:`:
  `{type: GaussianClassifier, args: {skill: 2.0}}`.
- **Parameter values** are usually plain scalars/lists and pass through
  unchanged. When a value must be a callable or object, it uses a single
  `$`-tagged reference (below).

## Parameter value references (`$`-tags)

| Tag | Meaning | Example |
|-----|---------|---------|
| `$type` | Construct a registered object | `{$type: L1TClassifier, args: {n_samples: 50000}}` |
| `$fn` | A named analytic callable | `{$fn: polynomial, coef: [0, 1, 0.5]}` |
| `$estimator` | Fit a callable from empirical data | `{$estimator: polynomial, degree: 2, file: wall.csv, x: "size (B)", y: "wall (s)"}` |
| `$data` | Load an array from a table/inline | `{$data: rates.csv, column: "Jet Rate"}` |
| `$ref` | Reuse an `anchors` value | `{$ref: identity}` |

`$fn` kinds: `identity`, `constant` (`value`), `linear` (`slope`, `intercept`),
`power` (`a`, `b`), `polynomial` (`coef`, lowest-order first).

Relative file paths in `$estimator`/`$data` resolve against the model file's
directory.

## Empirical data integration

Two complementary mechanisms:

**Build-time fitting (`$estimator`).** Turns measured curves *into* parameters.
An `Estimator` is callable (drops into a parameter slot) and self-describing
(`provenance()` returns the spec with fitted coefficients). So a dumped model
reloads without the original data file yet records where the numbers came from:

```yaml
"complexity (fn)":
  $estimator: polynomial
  degree: 2
  file: wall_time.csv     # empirical wall-time measurements
  x: "size (B)"
  y: "wall time (s)"
# after dump():  {$estimator: polynomial, degree: 2, coef: [...], source: {...}}
```

**Calibration (`calibrate`).** The inverse step: given observed outputs, adjust
declared free parameters to minimize the residual between prediction and
measurement. Reuses the immutable update path and averages `n_runs` executions
to absorb stochastic-classifier noise.

```json
{
  "free_parameters": [
    {"node": "L1T", "key": "op efficiency (J/op)", "bounds": [1e-13, 1e-11]}
  ],
  "measurements": [
    {"metric": "total power (W)", "value": 1.0e5, "weight": 1.0}
  ],
  "n_runs": 3
}
```

A measurement targets either a `metric` key or a `node` + `property`. Free
parameters need `bounds`; `init` defaults to the model's current value.

## Registering custom types

Domain classes become referenceable by registering them:

```python
from systemflow.io.registry import register

@register()                     # under the class name
class MyMutation(Mutate): ...

@register("Nice Name")          # under an explicit name
class MyMetric(Metric): ...
```

Built-in framework, HEP, and XRS classes are registered automatically.

## Round-trip fidelity

`load_model` produces ordinary framework objects, so everything downstream is
unchanged. `dump_model` is best-effort: scalars, lists, estimators, and
registered objects round-trip exactly; an anonymous non-identity lambda cannot be
recovered from a live object and is emitted as `{$unresolved: ...}` **with a
warning** rather than silently dropped. Define such callables with `$fn`/
`$estimator` to keep models fully reloadable.

## Limitations (v1.0)

- Multi-graph `System` orchestration (feedback loops, e.g. ptychography) is
  *parsed* but not yet *built* — load graphs individually and wire the `System`
  in Python. A `system:` block currently raises `NotImplementedError`.
- Object constructor args are recovered on dump only for known classes
  (classifiers). Custom objects dump as `{type: ...}` without args.
