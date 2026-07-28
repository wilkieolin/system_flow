"""
Copyright 2025, UChicago Argonne LLC.
Please refer to 'license' in the root directory for details and disclosures.

Command-line interface for the SystemFlow model definition standard.

This is the language-agnostic boundary: it reads a declarative model file and
emits JSON, so non-Python tools can drive SystemFlow via files/stdout.

    systemflow validate model.yaml
    systemflow run      model.yaml -o results.json
    systemflow dump     model.yaml -o normalized.yaml
    systemflow calibrate model.yaml measurements.json -o tuned.yaml
"""

import argparse
import json
import sys


def _cmd_validate(args) -> int:
    from systemflow.io import load_model
    try:
        graphs = load_model(args.model, return_dict=True)
    except NotImplementedError as e:
        # A parsed-but-unsupported feature (e.g. system:) still means the
        # document itself is structurally valid.
        print(f"OK (with unsupported feature): {e}")
        return 0
    except Exception as e:
        print(f"INVALID: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    total_nodes = sum(len(g.nodes) for g in graphs.values())
    print(f"OK: {len(graphs)} graph(s), {total_nodes} node(s).")
    for name, g in graphs.items():
        print(f"  - {name}: {len(g.nodes)} nodes, {len(g.links)} links, root={g.root}")
    return 0


def _cmd_run(args) -> int:
    from systemflow.io import Model
    model = Model.from_file(args.model)
    results = model.run(verbose=args.verbose)
    _emit(results, args.output)
    return 0


def _cmd_dump(args) -> int:
    from systemflow.io import Model
    model = Model.from_file(args.model)
    if args.output:
        warns = model.save(args.output)
        for w in warns:
            print(f"warning: {w}", file=sys.stderr)
        print(f"Wrote {args.output}")
    else:
        doc, warns = model.to_dict(with_warnings=True)
        for w in warns:
            print(f"warning: {w}", file=sys.stderr)
        json.dump(doc, sys.stdout, indent=2)
        sys.stdout.write("\n")
    return 0


def _cmd_calibrate(args) -> int:
    from systemflow.io import Model
    from systemflow.io.calibrate import calibrate

    model = Model.from_file(args.model)
    with open(args.measurements) as f:
        spec = json.load(f)
    result = calibrate(
        model,
        measurements=spec["measurements"],
        free_parameters=spec["free_parameters"],
        n_runs=spec.get("n_runs", 1),
    )
    if args.output:
        result.model.save(args.output)
        print(f"Wrote {args.output}")
    print(json.dumps(result.report, indent=2))
    return 0


def _emit(payload, output):
    text = json.dumps(payload, indent=2)
    if output:
        with open(output, "w") as f:
            f.write(text)
        print(f"Wrote {output}")
    else:
        print(text)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="systemflow", description="SystemFlow model tools.")
    sub = p.add_subparsers(dest="command", required=True)

    v = sub.add_parser("validate", help="Validate a model file.")
    v.add_argument("model")
    v.set_defaults(func=_cmd_validate)

    r = sub.add_parser("run", help="Execute a model and emit JSON results.")
    r.add_argument("model")
    r.add_argument("-o", "--output", help="Write results to this file (else stdout).")
    r.add_argument("--verbose", action="store_true")
    r.set_defaults(func=_cmd_run)

    d = sub.add_parser("dump", help="Normalize/round-trip a model file.")
    d.add_argument("model")
    d.add_argument("-o", "--output", help="Write to this file (else JSON to stdout).")
    d.set_defaults(func=_cmd_dump)

    c = sub.add_parser("calibrate", help="Refine parameters against measurements.")
    c.add_argument("model")
    c.add_argument("measurements", help="JSON with measurements + free_parameters.")
    c.add_argument("-o", "--output", help="Write the calibrated model here.")
    c.set_defaults(func=_cmd_calibrate)

    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
