"""
Thin compatibility proxy delegating to the standalone `opsis` package (`opsis.sam2_object_reconstructor`).
Canonical object-extraction code lives strictly in Opsis (https://github.com/silveremartin-dev/Opsis)
with zero code duplication in Praxis.
"""

import sys as _sys
import opsis.sam2_object_reconstructor as _opsis_mod

_sys.modules[__name__] = _opsis_mod
