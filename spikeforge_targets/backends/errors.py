"""Typed errors raised while compiling or running a backend."""

from typing import Optional

#: Status reported for a target that declares a spec but ships no verified
#: live SDK execution adapter yet, so no run is attempted.
STATUS_SPEC_ONLY = "spec_only"

#: Execution status of a backend that ships a verified execution adapter.
STATUS_EXECUTABLE = "executable"

#: Reason shared by every spec-only backend rejection.
SPEC_ONLY_REASON = (
    "no verified live SDK execution adapter is shipped yet"
)


class BackendUnavailableError(Exception):
    """Raised when a backend's SDK cannot be imported.

    The backend ``name`` and the pip ``extra`` that would install its SDK are
    stored as attributes so a caller can report an honest, named reason
    instead of parsing the message.
    """

    #: False for a merely absent SDK; spec-only errors override this.
    spec_only: bool = False

    def __init__(self, name: str, extra: str) -> None:
        """Record ``name`` and ``extra`` and build a clear message."""
        message = (
            f"backend {name!r} is unavailable: install the {extra!r} extra"
        )
        super().__init__(message)
        self.name: str = name
        self.extra: str = extra


class SpecOnlyBackendError(BackendUnavailableError):
    """Raised when a spec-only backend is asked to compile or run.

    A subclass of :class:`BackendUnavailableError` so existing
    ``unavailable`` handling applies, with ``spec_only`` set and a reason
    that names the missing verified adapter instead of an install hint.
    Installing an SDK alone does not make such a backend runnable.
    """

    spec_only = True

    def __init__(self, name: str, extra: str = "") -> None:
        """Record ``name`` and build the spec-only message."""
        message = (
            f"backend {name!r} is spec-only: {SPEC_ONLY_REASON}"
        )
        Exception.__init__(self, message)
        self.name: str = name
        self.extra: str = extra


class UnsupportedNodeError(ValueError):
    """Raised when lowering meets a node kind a target cannot express.

    Subclasses ``ValueError`` so existing lowering callers that catch
    ``ValueError`` keep working; ``node``, ``kind``, and ``target`` are
    stored so a caller can report the refusal without parsing the message.
    """

    def __init__(
        self, node: str, kind: str, target: Optional[str] = None
    ) -> None:
        """Record the offending node/kind and build a clear message."""
        owner = f" for target {target!r}" if target else ""
        message = f"lowering does not support node {node!r} "
        message += f"of kind {kind!r}{owner}"
        super().__init__(message)
        self.node: str = node
        self.kind: str = kind
        self.target: Optional[str] = target
