"""
BASE_INFRA.PY - Core Infrastructure Components
Implements version control, rollback, and hyperparameter tuning foundations
"""

import subprocess
import hashlib
import math
import numpy as np # type: ignore

from pathlib import Path
from typing import Dict, Any, Optional, Callable
from datetime import datetime

from deployment.rollback.code_rollback import reset_to_commit, rollforward_to_next_tag, get_sorted_tags # type: ignore
from deployment.rollback.model_rollback import rollback_model, validate_backup_integrity, rollforward_model # type: ignore
from src.tuning.tuner import HyperparamTuner as BaseTuner # type: ignore
from ..governance.effect_boundary import guard_effect
from .utils.config_loader import load_global_config, get_config_section
from .utils.evaluation_helpers import *
from .utils.evaluation_errors import *
from .evaluators_memory import EvaluatorsMemory
from logs.logger import get_logger, PrettyPrinter # pyright: ignore[reportMissingImports]

logger = get_logger("Infrastructure Manager")
printer = PrettyPrinter()

MODULE_VERSION = "2.3.0"


class InfrastructureManager:
    """Orchestrates core infrastructure operations"""
    
    def __init__(self, evaluation_function: Optional[Callable[[Any], float]] = None):
        self._evaluation_function = evaluation_function
        self.last_tuning_score: Optional[float] = None
        self.config = load_global_config()
        self.manager_config = get_config_section('infrastructure_manager')
        self.hazard_config = get_config_section('initial_hazard_rates')
        self.system_failure = self.hazard_config.get('system_failure')
        self.sensor_failure = self.hazard_config.get('sensor_failure')
        self.unexpected_behavior = self.hazard_config.get('unexpected_behavior')

        # Initialize components with proper configuration
        self.memory = EvaluatorsMemory()
        self.rollback = RollbackSystem(self.config.get("rollback", {}))
        self.tuner = self._init_tuner() if evaluation_function is not None else None

        logger.info("Infrastructure Manager initialized with %s strategy",
                   self.config.get('tuning_strategy', 'bayesian'))

    def _init_tuner(self):
        """Initialize tuner using infrastructure manager config"""
        return EvalTuner(model_type=None,
            evaluation_function=self._agent_evaluator)

    def _agent_evaluator(self, params):
        """Only evaluate tuning against an explicitly supplied real objective."""
        if self._evaluation_function is None:
            raise RuntimeError("No validated evaluation objective configured for tuning.")
        value = self._evaluation_function(params)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("Tuning objective must produce a finite numeric score.")
        return float(value)

    def full_tuning_cycle(self):
        """Complete tuning cycle only with a supplied objective."""
        if self.tuner is None:
            raise RuntimeError("Tuning is disabled until a validated evaluation objective is provided.")
        try:
            result = self.tuner.run_safe_tuning()
            self._update_risk_profile(result)
            return result
        except Exception as e:
            logger.error("Tuning cycle failed: %s", str(e))
            # EvalTuner owns snapshot restoration. Avoid a second rollback here.
            raise

    def automated_tuning_cycle(self):
        """Complete tuning cycle with safety mechanisms"""
        if self.tuner is None:
            return {"status": "disabled", "reason": "missing_validated_tuning_objective"}
        try:
            return self.tuner.run_safe_tuning()
        except Exception as e:
            logger.error(f"Automated tuning cycle failed: {str(e)}")
            return None

    def _update_risk_profile(self, tuning_result):
        """Update risk adaptation parameters based on tuning results"""
        if hasattr(tuning_result, "best_score"):
            score = tuning_result.best_score
        else:
            score = tuning_result.get("best_score", tuning_result.get("score", 0.2))
        if score is None or isinstance(score, bool):
            raise ValueError("Tuning result lacks an independently measured score")
        numeric = float(score)
        if not math.isfinite(numeric):
            raise ValueError("Tuning result score must be finite")
        # Initial hazard priors are a mapping. Never overwrite them with a
        # scalar derived from optimizer output.
        self.last_tuning_score = numeric
        logger.info("Recorded validated tuning score %.4f; hazard priors unchanged", numeric)
        return numeric

    def emergency_rollback(self):
        """Safe rollback entry point"""
        guard_effect("subprocess", "git")
        status = subprocess.check_output(['git', 'status', '--porcelain']).decode()
        if status.strip():
            logger.error("Aborting rollback: Uncommitted changes detected")
            raise RuntimeError("Commit changes before rollback")
        
        return self.rollback.full_rollback()

    def _get_last_stable_version(self) -> Dict[str, str]:
        """Retrieve last validated system state by checking git and model backups."""
        guard_effect("subprocess", "git")
        result = subprocess.check_output(['git', 'describe', '--abbrev=0']).decode().strip()
        try:
            # 1. Get previous Git commit (one before HEAD)
            prev_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD~1']).decode().strip()

            # 2. Get the latest model backup available
            backup_dir = Path(self.config['rollback']['backup_dir'])
            backups = sorted(backup_dir.glob('*.pt'), key=lambda p: p.stat().st_mtime, reverse=True)

            if not backups:
                raise FileNotFoundError("No model backups found!")

            latest_backup = backups[0]
            model_version = latest_backup.stem  # Example: "v1.4.2"

            # 3. Optionally verify integrity
            if not validate_backup_integrity(latest_backup, latest_backup):
                raise ValueError("Latest model backup integrity check failed.")

            return {'commit': prev_commit, 'model': latest_backup.stem}

        except Exception as e:
            logger.error(f"Failed to retrieve last stable version: {str(e)}")
            # As fallback: assume current commit and no model rollback
            current_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip()
            return {
                'commit': current_commit,
                'model': 'unknown'
            }

    def rollforward(self):
        """Roll forward to a newer system version if available"""
        try:
            return rollforward_model()
        except Exception as e:
            logger.error(f"Rollforward failed: {str(e)}")
            return False

    def rollforward_code(self):
        """Roll forward to a newer code version if available"""
        guard_effect("subprocess", "git")
        try:
            status = subprocess.check_output(['git', 'status', '--porcelain']).decode()
            if status.strip():
                logger.error("Aborting rollforward: Uncommitted changes detected")
                raise RuntimeError("Commit changes before rollforward")
            
            return rollforward_to_next_tag()
        except Exception as e:
            logger.error(f"Code rollforward failed: {str(e)}")
            return False

class RollbackSystem:
    """Implements atomic rollback operations across code and model versions"""
    
    def __init__(self, config):
        self.backup_dir = Path(config.get('backup_dir', 'models/backups/'))
        self.model_dir = Path(config.get('model_dir', 'models/'))
        self._verify_directories()

    def _verify_directories(self):
        """Ensure required directories exist with proper permissions"""
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def full_rollback(self, commit_hash: Optional[str] = None, model_version: Optional[str] = None):
        """Interactive rollback with confirmation and version selection"""
        if (commit_hash is None) != (model_version is None):
            raise ValueError("commit_hash and model_version must be provided together")
        if commit_hash is not None and model_version is not None:
            return self._commit_rollbacks(commit_hash, model_version)

        print("\n=== ROLLBACK WARNING ===")
        print("This will revert both code and model to previous versions.")
        print("Any uncommitted changes will be lost!\n")
        
        confirm = input("Are you absolutely sure? (type 'confirm' to proceed): ").lower()
        if confirm != 'confirm':
            logger.info("Rollback aborted by user")
            return False

        # Get available versions
        code_versions = self.get_available_code_versions()
        model_versions = self.get_available_model_versions()

        if not code_versions or not model_versions:
            logger.error("No rollback targets available")
            return False

        # Display code versions
        print("\nAvailable code versions:")
        for idx, (tag, ts) in enumerate(code_versions[:10]):
            print(f"{idx+1}. {tag} ({ts})")

        # Get user selection
        try:
            code_choice = int(input("\nEnter code version number: "))-1
            selected_code = code_versions[code_choice][0]
            
            print("\nAvailable model versions:")
            for idx, (name, ts) in enumerate(model_versions[:10]):
                print(f"{idx+1}. {name} ({ts.strftime('%Y-%m-%d %H:%M')})")
            
            model_choice = int(input("\nEnter model version number: "))-1
            selected_model = model_versions[model_choice][0]
        except (ValueError, IndexError):
            logger.error("Invalid selection")
            return False

        # Execute rollback
        return self._commit_rollbacks(selected_code, selected_model)

    def get_available_code_versions(self):
        return [(tag, ts.isoformat()) for tag, ts in get_sorted_tags()]

    def get_available_model_versions(self):
        backups = sorted(
            [d for d in self.backup_dir.iterdir() if d.is_dir() and d.name.startswith("rollback_")],
            key=lambda x: x.name, 
            reverse=True
        )
        return [
            (b.name, datetime.strptime(b.name.removeprefix("rollback_"), "%Y%m%d_%H%M%S")) 
            for b in backups
        ]

    def _create_backup(self, commit_hash: str):
        """Restore tracked files from a validated commit snapshot."""
        guard_effect("subprocess", "git")
        try:
            # Check for uncommitted changes
            status = subprocess.check_output(['git', 'status', '--porcelain']).decode()
            if status.strip():
                logger.error("Aborting rollback: Uncommitted changes detected")
                raise RuntimeError("Commit changes before rollback")
            
            subprocess.run(['git', 'checkout', commit_hash, '--', '.'], check=True)
            logger.info(f"Checked out files from {commit_hash}")
            return True
        except subprocess.CalledProcessError as e:
            logger.error(f"Rollback failed: {str(e)}")
            return False

    def _rollback_code_prepare(self, commit_hash: str) -> bool:
        """Validate and stage code rollback"""
        guard_effect("subprocess", "git")
        try:
            # Verify commit exists
            subprocess.run(['git', 'cat-file', '-e', commit_hash], check=True)
            logger.info(f"Validated commit {commit_hash} for rollback")
            return True
        except subprocess.CalledProcessError:
            logger.error(f"Invalid commit hash: {commit_hash}")
            return False

    def _rollback_model_prepare(self, model_version: str) -> bool:
        """Validate model backup integrity"""
        model_path = self.backup_dir / f"{model_version}.pt"
        current_model = self.model_dir / "current.pt"
        
        if not validate_backup_integrity(model_path, current_model):
            logger.error(f"Model backup integrity check failed for {model_version}")
            return False
        return True

    def _commit_rollbacks(self, commit_hash: str, model_version: str) -> bool:
        """Execute the actual rollback operations"""
        try:
            # Reset code
            reset_to_commit(commit_hash, hard=True)
            # Restore model
            rollback_model(str(self.model_dir), str(self.backup_dir))
            logger.info(f"Successfully rolled back to commit {commit_hash} and model {model_version}")
            return True
        except Exception as e:
            logger.error(f"Rollback commit failed: {str(e)}")
            return False

    def rollforward_code(self):
        guard_effect("subprocess", "git")
        try:
            status = subprocess.check_output(['git', 'status', '--porcelain']).decode()
            if status.strip():
                logger.info("Stashing uncommitted changes temporarily...")
                subprocess.run(['git', 'stash', '--include-untracked'], check=True)
                
            success = rollforward_to_next_tag()
            
            if status.strip():
                subprocess.run(['git', 'stash', 'pop'], check=True)
            return success
        except Exception as e:
            logger.error(f"Code rollforward failed: {str(e)}")
            return False

class EvalTuner(BaseTuner):
    """Extended tuner with rollback integration"""
    def __init__(self, evaluation_function, model_type=None, **kwargs):
        super().__init__(model_type=model_type,
            evaluation_function=evaluation_function)
        self.rollback = RollbackSystem(kwargs.get('rollback_config', {}))
        self.best_state = None

    def _get_config_path(self, strategy):
        """Resolve config path based on strategy"""
        return f"src/tuning/configs/generated_config_{strategy}.json"

    def _create_snapshot(self) -> Dict[str, Any]:
        """Capture current system state for potential rollback"""
        guard_effect("subprocess", "git")
        return {
            'model_hash': self._model_checksum(),
            'commit_hash': subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode().strip(),
            'timestamp': datetime.now().isoformat()
        }

    def _model_checksum(self) -> str:
        """Generate content hash for current model"""
        model_file = self.rollback.model_dir / "current.pt"
        if not model_file.exists():
            logger.warning("Model file not found: %s", model_file)
            return "00000000"  # fallback hash
        return hashlib.sha256(model_file.read_bytes()).hexdigest()

    def run_safe_tuning(self):
        """Execute tuning with automatic rollback on failure"""
        initial_state = self._create_snapshot()

        try:
            result = super().run_tuning_pipeline()
            min_score = float(self._tuning_config.get("min_score", 0.7))
            if result.best_score is None or result.best_score < min_score:
                raise ValueError("Tuning resulted in suboptimal model")
            return result
        except Exception as e:
            # An evaluator must not hard-reset code or restore model binaries
            # automatically on a tuning exception. Record the snapshot for
            # explicit, separately authorized recovery instead.
            logger.error("Tuning failed; no automatic destructive rollback: %s", e)
            self.best_state = initial_state
            raise

    def _execute_rollback(self, snapshot: Dict[str, Any]):
        """Restore system state from snapshot"""
        logger.info("Initiating tuning rollback...")
        success = self.rollback.full_rollback(
            commit_hash=snapshot['commit_hash'],
            model_version=snapshot['model_hash'][:8]
        )
        
        if success:
            logger.info("Successfully restored pre-tuning state")
        else:
            logger.critical("Failed to restore system state after tuning failure!")


__all__ = [
    "InfrastructureManager",
    "RollbackSystem",
    "EvalTuner",
]


if __name__ == "__main__":
    print("\n=== Running Infrastructure Manager ===\n")
    printer.status("Init", "Infrastructure Manager initialized", "info")

    infra = InfrastructureManager()
    print(infra)

    print(f"\n* * * * * Phase 2 * * * * *\n")
    result = {'score': 0.85}
    update_risk = infra._update_risk_profile(tuning_result=result)
    auto_tune = infra.automated_tuning_cycle()

    printer.pretty("AUTO", auto_tune, "success" if auto_tune else "error")
    printer.pretty("CYCLE", update_risk, "success" if update_risk else "error")

    print(f"\n* * * * * Phase 3 * * * * *\n")

    print("\n=== Successfully Ran Infrastructure Manager ===\n")
