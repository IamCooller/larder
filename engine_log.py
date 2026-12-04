"""The engine's start-up and per-request notes, printed unless an entry point switched them off."""

import os
import sys

# On Linux MLX's CUDA graph cache is capped, since by default it keeps a graph for every new prefill shape in driver memory.
GRAPH_CACHE = "16"
if sys.platform.startswith("linux"):
    os.environ.setdefault("MLX_CUDA_GRAPH_CACHE_SIZE", GRAPH_CACHE)
    os.environ.setdefault("MLX_ENABLE_CACHE_THRASHING_CHECK", "0")

class _Qwen4Finder:
    """Serves mlx_lm.models.qwen4_exp and inkling2 from the vendored copies when the installed mlx-lm has none (PyPI's)."""

    def find_spec(self, name, path=None, target=None):
        import importlib.util
        here = os.path.dirname(os.path.abspath(__file__))
        if name in ("mlx_lm.models.inkling2", "mlx_lm.models.inkling2_loop"):
            # inkling2_loop is the checkpoints' model_type, which the mlx-lm PR maps to inkling2.
            pkg = os.path.join(here, "inkling2_vendor")
            return importlib.util.spec_from_file_location(name, os.path.join(pkg, "__init__.py"),
                                                          submodule_search_locations=[pkg])
        if name != "mlx_lm.models.qwen4_exp":
            return None
        return importlib.util.spec_from_file_location(name, os.path.join(here, "qwen4_exp_vendor.py"))


sys.meta_path.append(_Qwen4Finder())    # last in line: the fork's own qwen4_exp wins where it exists

verbose = True     # library users and tests see every note; chat.py and server.py turn them off without --verbose


def set_verbose(on):
    global verbose
    verbose = bool(on)


def note(*args, **kwargs):
    """print() for what only someone debugging the engine wants to read."""
    if verbose:
        print(*args, **kwargs)
