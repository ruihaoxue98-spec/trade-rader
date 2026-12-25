"""Runtime facade bridge ensuring mock.patch('monitor.xxx') and monitor.ATTR reassignment
propagate cleanly into internal radar.* submodules without circular imports.
"""

import sys
from typing import Any, Dict

_MISSING = object()
_ORIGINALS: Dict[str, Any] = {}


def register_originals(mapping: Dict[str, Any]) -> None:
    """Record the original objects re-exported by the root `monitor` facade."""
    _ORIGINALS.update(mapping)


def resolve(name: str, local_current: Any) -> Any:
    """Resolve a symbol with dual-patching support:
    - If `monitor.<name>` has been monkey-patched or reassigned (differs by identity
      from the registered original), return the patched attribute on `monitor`.
    - Otherwise return `local_current`, allowing direct patching on `radar.<submodule>`.
    """
    facade = sys.modules.get("monitor")
    if facade is not None:
        facade_val = getattr(facade, name, _MISSING)
        if facade_val is not _MISSING:
            orig = _ORIGINALS.get(name, _MISSING)
            if orig is _MISSING or facade_val is not orig:
                return facade_val
    return local_current
