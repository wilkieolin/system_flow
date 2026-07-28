"""
Copyright 2025, UChicago Argonne LLC.
Please refer to 'license' in the root directory for details and disclosures.

Type registry for the SystemFlow model definition standard.

Declarative model documents reference framework classes by name (e.g.
``type: HEPDetector``). Python class objects cannot live in a YAML/JSON file, so
this registry maps stable string names to the classes that implement them. The
loader resolves those names here; the dumper writes them back.

Built-in framework classes are registered in :func:`register_builtins` (called
automatically when :mod:`systemflow.io` is imported). Domain packages or external
code can add their own with the :func:`register` decorator::

    from systemflow.io.registry import register

    @register()               # registered under the class name
    class MyMutation(Mutate):
        ...

    @register("Nice Name")    # registered under an explicit name
    class MyMetric(Metric):
        ...
"""

from typing import Optional, Type

# Global name -> class table. A single flat namespace keeps references simple;
# category is tracked only for nicer error messages and introspection.
_REGISTRY: dict[str, type] = {}
_CATEGORY: dict[str, str] = {}

_builtins_loaded = False


def register(name_or_cls=None, *, category: Optional[str] = None):
    """
    Register a class so it can be referenced by name in a model document.

    Usable as ``@register``, ``@register("Explicit Name")``, or called directly
    as ``register(cls, category="mutation")``.
    """
    def _apply(cls: type) -> type:
        key = name_or_cls if isinstance(name_or_cls, str) else cls.__name__
        if key in _REGISTRY and _REGISTRY[key] is not cls:
            raise ValueError(
                f"Registry name {key!r} already bound to {_REGISTRY[key]!r}; "
                f"cannot rebind to {cls!r}."
            )
        _REGISTRY[key] = cls
        if category is not None:
            _CATEGORY[key] = category
        return cls

    # Called directly as register(cls) / register(cls, category=...)
    if isinstance(name_or_cls, type):
        return _apply(name_or_cls)
    # Used as a decorator, with or without an explicit name string.
    return _apply


def get(name: str, expected_base: Optional[type] = None) -> type:
    """
    Look up a registered class by name.

    Args:
        name: The registered name.
        expected_base: If given, assert the resolved class is a subclass of it.

    Raises:
        KeyError: If the name is not registered (with suggestions).
        TypeError: If ``expected_base`` is given and not satisfied.
    """
    register_builtins()
    if name not in _REGISTRY:
        # Offer close matches to make typos easy to fix.
        import difflib
        suggestions = difflib.get_close_matches(name, _REGISTRY.keys(), n=3)
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        raise KeyError(f"Unknown type {name!r} in model definition.{hint}")
    cls = _REGISTRY[name]
    if expected_base is not None and not (isinstance(cls, type) and issubclass(cls, expected_base)):
        raise TypeError(
            f"Type {name!r} resolves to {cls!r}, which is not a "
            f"{expected_base.__name__}."
        )
    return cls


def name_for(cls_or_obj) -> Optional[str]:
    """
    Reverse lookup: return the registered name for a class or instance, or None.

    Used by the dumper to serialize objects back to ``type:`` references.
    """
    register_builtins()
    cls = cls_or_obj if isinstance(cls_or_obj, type) else type(cls_or_obj)
    for key, registered in _REGISTRY.items():
        if registered is cls:
            return key
    return None


def registered_names(category: Optional[str] = None) -> list[str]:
    """List all registered names, optionally filtered by category."""
    register_builtins()
    if category is None:
        return sorted(_REGISTRY.keys())
    return sorted(k for k in _REGISTRY if _CATEGORY.get(k) == category)


def register_builtins() -> None:
    """
    Register all built-in framework classes. Idempotent and lazy so that
    importing :mod:`systemflow.io.registry` never triggers heavy imports until a
    lookup actually needs them.
    """
    global _builtins_loaded
    if _builtins_loaded:
        return
    # Mark loaded *before* importing to avoid recursion if a registered module
    # imports back into the io package.
    _builtins_loaded = True

    from systemflow import node, merges, mutations, metrics

    # Merges
    register(merges.OverwriteMerge, category="merge")

    # Transports / links
    register(node.DummyTransport, category="transport")
    register(node.DefaultLink, category="link")

    # Generic mutations
    for cls_name in (
        "DummyMutate", "InputMessage", "InputExecutionGraph", "CollectImage",
        "CollectTemperature", "Convolve", "FourierTransform2D",
        "GaussianClassify", "ClassifiedStorageRate", "DataRate", "StorageRate",
        "StoreImage",
    ):
        cls = getattr(mutations, cls_name, None)
        if cls is not None:
            register(cls, category="mutation")

    # Generic metrics
    register(metrics.TotalOps, category="metric")
    register(metrics.TotalLatency, category="metric")

    # Classifiers
    from systemflow import classifier
    for cls_name in ("DummyClassifier", "GaussianClassifier", "L1TClassifier", "HLTClassifier"):
        cls = getattr(classifier, cls_name, None)
        if cls is not None:
            register(cls, category="classifier")

    # HEP domain (optional import; skip cleanly if unavailable)
    try:
        from systemflow.hep import mutations as hep_mut, metrics as hep_met
        for cls in (hep_mut.HEPDetector, hep_mut.HEPProcessor):
            register(cls, category="mutation")
        register(hep_mut.HEPMerge, category="merge")
        register(hep_mut.HEPLinkTransport, category="transport")
        for cls in (hep_met.PipelineContingency, hep_met.SystemPower,
                    hep_met.Productivity, hep_met.ScaledPower):
            register(cls, category="metric")
    except Exception:
        pass

    # XRS domain (optional)
    try:
        from systemflow import xrs
        for cls_name in ("PositionSample", "FlatFieldCorrection", "MaskCorrection",
                         "PhaseReconstruction2D", "PhaseReconstruction3D"):
            cls = getattr(xrs, cls_name, None)
            if cls is not None:
                register(cls, category="mutation")
    except Exception:
        pass
