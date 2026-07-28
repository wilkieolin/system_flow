"""
Copyright 2025, UChicago Argonne LLC.
Please refer to 'license' in the root directory for details and disclosures.

The SystemFlow model definition standard: load, save, and calibrate models
declaratively from YAML/JSON so other packages can drive SystemFlow without
building framework objects by hand.

Primary entry points:

    from systemflow.io import load_model
    graph = load_model("model.yaml")
    result = graph()

    from systemflow.io import Model
    model = Model.from_file("model.yaml")
    results = model.run()          # JSON-serializable
"""

from systemflow.io.registry import register, register_builtins
from systemflow.io.loader import load_model, load_document

__all__ = ["register", "register_builtins", "load_model", "load_document"]

# Optional conveniences: available once their phases land. Import lazily so the
# core loader has no hard dependency on later phases.
try:  # pragma: no cover - convenience re-exports
    from systemflow.io.dumper import dump_model  # noqa: F401
    __all__.append("dump_model")
except Exception:
    pass

try:  # pragma: no cover
    from systemflow.io.facade import Model  # noqa: F401
    __all__.append("Model")
except Exception:
    pass

try:  # pragma: no cover
    from systemflow.io.calibrate import calibrate, CalibrationResult  # noqa: F401
    __all__ += ["calibrate", "CalibrationResult"]
except Exception:
    pass
