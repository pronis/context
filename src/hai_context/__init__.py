"""The old name of `pronis_context`, kept while configs and other repositories still import `hai_context` (rename plan R2; removed in R7).

`import hai_context.x` gives the very module `pronis_context.x`, never a second copy, so module state, `mock.patch`
targets and class identity stay shared, and `python -m hai_context...` runs the new module's code.
"""

import importlib
import importlib.abc
import importlib.util
import sys

_OLD, _NEW = __name__, "pronis_context"


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if not name.startswith(_OLD + "."):
            return None
        real = importlib.util.find_spec(_NEW + name[len(_OLD):])
        if real is None:
            return None
        spec = importlib.util.spec_from_loader(name, self, origin=real.origin,
                                               is_package=real.submodule_search_locations is not None)
        spec.loader_state = real
        return spec

    def create_module(self, spec):
        return importlib.import_module(spec.loader_state.name)

    def exec_module(self, module):
        # Loading stamped the alias spec on the real module: give it its own back.
        module.__spec__ = module.__spec__.loader_state if module.__spec__.loader is self else module.__spec__

    def get_code(self, name):  # runpy: `python -m hai_context.x`
        real = importlib.util.find_spec(_NEW + name[len(_OLD):])
        return real.loader.get_code(real.name)


sys.meta_path.insert(0, _Alias())
sys.modules[_OLD] = importlib.import_module(_NEW)
