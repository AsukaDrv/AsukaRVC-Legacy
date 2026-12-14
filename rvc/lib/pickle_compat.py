"""Load checkpoints that were pickled with libraries we do not install.

The original HuBERT/ContentVec checkpoint (hubert_base.pt) was saved by fairseq
and contains pickled fairseq objects (configs, dictionaries). Unpickling those
normally fails with ``ModuleNotFoundError: No module named 'fairseq'``.

``TolerantUnpickler`` returns a harmless stand-in for any class whose module is
not installed. The tensors, which are what we need, load unchanged.

Use it with torch.load:
    torch.load(path, map_location="cpu", weights_only=False, pickle_module=TOLERANT_PICKLE)
"""

import pickle
import types

_stand_ins = {}


class _StandIn:
    """Accepts any constructor arguments and state, and can be called like the original."""

    def __init__(self, *args, **kwargs):
        self._args = args
        self._kwargs = kwargs

    def __setstate__(self, state):
        self._state = state

    def __call__(self, *args, **kwargs):
        return self


class TolerantUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            key = (module, name)
            if key not in _stand_ins:
                _stand_ins[key] = type(name, (_StandIn,), {"__module__": module})
            return _stand_ins[key]


# torch.load needs a module-like object with .Unpickler, .load and .loads
TOLERANT_PICKLE = types.ModuleType("rvc_tolerant_pickle")
TOLERANT_PICKLE.Unpickler = TolerantUnpickler
TOLERANT_PICKLE.load = pickle.load
TOLERANT_PICKLE.loads = pickle.loads
