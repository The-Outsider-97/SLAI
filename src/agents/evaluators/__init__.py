"""Public subsystem exports, loaded on demand like src.agents."""
from importlib import import_module

# Preserve both export order and the original last-module-wins resolution.
_EXPORTS_BY_MODULE = {'evaluators_memory': ('MemoryEntryMetadata', 'MemoryEntry', 'EvaluatorsMemory'),
 'adaptive_risk': ('SAFETY_CASE_SCHEMA',
                   'HazardBayesianState',
                   'RiskObservation',
                   'SchedulerJob',
                   'BackgroundScheduler',
                   'RiskAdaptation'),
 'autonomous_evaluator': ('AutonomousEvaluator',
                          'AutonomousEvaluationSummary',
                          'TaskEvaluationRecord',
                          'TaskMetrics'),
 'behavioral_validator': ('BehavioralTestCase',
                          'FailureMode',
                          'TestExecutionRecord',
                          'BehavioralValidator'),
 'efficiency_evaluator': ('EfficiencyHistoryRecord',
                          'BaselineComparison',
                          'EfficiencyEvaluationResult',
                          'EfficiencyEvaluator'),
 'performance_budget_evaluator': ('BudgetContract',
                                  'ContractCheckResult',
                                  'PerformanceBudgetEvaluator'),
 'performance_evaluator': ('_HIGHER_IS_BETTER',
                           '_LOWER_IS_BETTER',
                           'BaselineComparison',
                           'ThresholdAssessment',
                           'PerformanceEvaluationResult',
                           'PerformanceEvaluator'),
 'resource_utilization_evaluator': ('_METRIC_ORDER',
                                    'ResourceSnapshot',
                                    'ResourceEvaluationResult',
                                    'ResourceUtilizationEvaluator'),
 'safety_evaluator': ('SafetyIncidentMetrics', 'SafetyEvaluationResult', 'SafetyEvaluator'),
 'statistical_evaluator': ('StatisticalEvaluationResult', 'StatisticalEvaluator')}
_EXPORT_MODULE = {name: module for module, names in _EXPORTS_BY_MODULE.items() for name in names}
__all__ = [name for names in _EXPORTS_BY_MODULE.values() for name in names]


def __getattr__(name):
    module = _EXPORT_MODULE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
