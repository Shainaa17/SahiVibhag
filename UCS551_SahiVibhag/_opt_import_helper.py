import importlib.util
from pathlib import Path

_mod_path = Path(__file__).parent / "07_optimization_module" / "optimizers.py"
_spec = importlib.util.spec_from_file_location("optimizers", _mod_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

get_optimizer_fn = _mod.get_optimizer
