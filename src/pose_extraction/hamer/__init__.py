import sys
import types
import numpy as np

# Ensure chumpy dummy module is available for unpickling legacy MANO models
if 'chumpy' not in sys.modules:
    class DummyCh(np.ndarray):
        def __new__(cls, *args, **kwargs):
            if len(args) > 0 and isinstance(args[0], np.ndarray):
                return np.asarray(args[0]).view(cls)
            return np.zeros(0).view(cls)
        def __setstate__(self, state):
            pass

    m = types.ModuleType('chumpy')
    m.__path__ = []
    m.Ch = DummyCh
    m.ch = DummyCh
    sys.modules['chumpy'] = m

    for sub in ['reordering', 'ch', 'linalg', 'utils']:
        sm = types.ModuleType(f'chumpy.{sub}')
        sm.Select = DummyCh
        sm.select = DummyCh
        sm.Ch = DummyCh
        sm.ch = DummyCh
        sys.modules[f'chumpy.{sub}'] = sm
