"""Torch-compatible ``torch._ops`` surface used by the MSAdapter frontend."""

_UNKNOWN_NAMESPACE = "unknown"
_UNKNOWN_OPNAME = "unknown"
_DEFAULT_OVERLOAD = "default"
_UNKNOWN_QUALIFIED_NAME = f"{_UNKNOWN_NAMESPACE}::{_UNKNOWN_OPNAME}.{_DEFAULT_OVERLOAD}"


def _split_qualified_name(qualified_name):
    """Split ``"<namespace>::<opname>.<overload>"`` into its three parts.

    A value without the ``"::"`` separator is taken as the bare op name and gets the
    ``"unknown"`` namespace, so ``str()`` never starts with a dot. A missing overload
    part becomes ``"default"``. Values that are not non-empty strings fall back to a
    placeholder so objects can be built before the schema is resolved.
    """
    if isinstance(qualified_name, str) and qualified_name:
        namespace, _, rest = qualified_name.partition("::")
        if not rest:
            namespace, rest = _UNKNOWN_NAMESPACE, namespace
    else:
        return _UNKNOWN_NAMESPACE, _UNKNOWN_OPNAME, _DEFAULT_OVERLOAD
    opname, _, overload = rest.partition(".")
    return namespace, opname, overload or _DEFAULT_OVERLOAD


class OpOverload:
    """Operator overload with torch-compatible naming attributes and ``str()``.

    MSAdapter uses its own constructor signature, ``(qualified_name=None, op=None)``.
    Calling the overload runs the bound ``op`` when supplied and raises
    ``NotImplementedError`` otherwise.
    """

    def __init__(self, qualified_name=None, op=None):
        self._qualified_name = qualified_name
        self._op = op
        self._namespace, self._opname, self._overloadname = _split_qualified_name(qualified_name)
        self.__name__ = f"{self._opname}.{self._overloadname}"

    def __call__(self, *args, **kwargs):
        if self._op is not None:
            return self._op(*args, **kwargs)
        raise NotImplementedError(f"OpOverload {self._qualified_name} is not implemented")

    def __repr__(self):
        return f"OpOverload({self._qualified_name})"

    def name(self):
        """Return the fully qualified name, for example ``"aten::add.Tensor"``."""
        if isinstance(self._qualified_name, str) and self._qualified_name:
            return self._qualified_name
        return _UNKNOWN_QUALIFIED_NAME

    def __str__(self):
        """Return ``"<namespace>.<opname>.<overload>"``, for example ``"aten.add.Tensor"``."""
        return f"{self._namespace}.{self._opname}.{self._overloadname}"


class OpOverloadPacket:
    """Operator packet with torch-compatible naming attributes and ``str()``.

    MSAdapter uses its own constructor signature,
    ``(qualified_op_name=None, op=None, overload_names=None)``.
    The packet is a peer of :class:`OpOverload` and uses the bare operator name as ``__name__``.
    """

    def __init__(self, qualified_op_name=None, op=None, overload_names=None):
        self._qualified_op_name = qualified_op_name
        self._namespace, self.__name__, _ = _split_qualified_name(qualified_op_name)
        self._op = op
        self._overload_names = list(overload_names) if overload_names is not None else []

    def __call__(self, *args, **kwargs):
        if self._op is not None:
            return self._op(*args, **kwargs)
        raise NotImplementedError(f"OpOverloadPacket {self._qualified_op_name} is not implemented")

    def __repr__(self):
        return f"<OpOverloadPacket(op='{self._namespace}.{self.__name__}')>"

    def __str__(self):
        """Return ``"<namespace>.<opname>"``, for example ``"aten.add"``."""
        return f"{self._namespace}.{self.__name__}"

    def overloads(self):
        """Return the overload names, reporting an empty name as ``"default"``."""
        return [name if name else _DEFAULT_OVERLOAD for name in self._overload_names]


__all__ = ['OpOverload', 'OpOverloadPacket']
