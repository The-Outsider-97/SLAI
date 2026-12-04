"""Optional services must not make unrelated functions unimportable."""
import ast
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_function_exports_preserve_module_contracts():
    import src.functions as functions
    expected = []
    for module in functions._EXPORTS_BY_MODULE:
        tree = ast.parse((ROOT / "src/functions" / f"{module}.py").read_text(encoding="utf-8"))
        declared = next(ast.literal_eval(node.value) for node in tree.body
                        if isinstance(node, ast.Assign) and any(
                            isinstance(target, ast.Name) and target.id == "__all__" for target in node.targets))
        assert tuple(declared) == functions._EXPORTS_BY_MODULE[module]
        expected.extend(declared)
    assert functions.__all__ == expected
    assert set(expected) <= set(dir(functions))


def test_unrelated_function_imports_work_without_phone_sdk():
    code = """
import importlib.abc, sys
class BlockPhone(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'phonenumbers':
            raise ModuleNotFoundError('optional phone SDK unavailable', name=fullname)
sys.meta_path.insert(0, BlockPhone())
import src.functions as functions
from src.functions.ratelimiter import RateLimiter
assert functions.RateLimiter is RateLimiter
assert functions.RateLimiter is functions.RateLimiter
assert 'src.functions.phone_verification' not in sys.modules
try:
    functions.PhoneVerificationService
except ModuleNotFoundError as exc:
    assert exc.name == 'phonenumbers'
else:
    raise AssertionError('optional dependency failure was hidden')
try:
    functions.nonexistent_export
except AttributeError:
    pass
else:
    raise AssertionError('unknown export did not fail')
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                            text=True, timeout=30)
    assert result.returncode == 0, result.stderr



def test_safety_and_evaluation_infrastructure_do_not_import_ml_frameworks():
    code = """
import importlib.abc, sys
class BlockML(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','numpy','scipy','sklearn','statsmodels','pandas','pyarrow'}:
            raise ImportError('optional framework unavailable: '+fullname)
sys.meta_path.insert(0, BlockML())
from src.agents.safety.utils import config_loader as safety_config
from src.agents.evaluators.utils import config_loader as evaluation_config
from src.agents.safety import SecureMemory
from src.agents.evaluators import PerformanceBudgetEvaluator
assert callable(SecureMemory) and callable(PerformanceBudgetEvaluator)
assert safety_config.DEFAULT_CONFIG_PATH and evaluation_config.DEFAULT_CONFIG_PATH
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                            text=True, timeout=30)
    assert result.returncode == 0, result.stderr
