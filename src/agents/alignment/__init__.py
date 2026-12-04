"""Alignment public API with optional specialist dependencies loaded on demand."""
from importlib import import_module

_EXPORT_MODULES = {
    'AlignmentAssessment': 'assessment',
    'AlignmentAssessor': 'assessment',
    'AlignmentDimension': 'assessment',
    'AlignmentEvidence': 'assessment',
    'AlignmentMemory': 'alignment_memory',
    'AlignmentModelBundle': 'learned_models',
    'AlignmentRuntimeHealth': 'runtime',
    'AlignmentStatus': 'assessment',
    'AlignmentSubsystem': 'runtime',
    'AlignmentTrajectoryTracker': 'assessment',
    'BiasDetector': 'bias_detection',
    'ConflictRecord': 'assessment',
    'ConstraintRecord': 'ethical_constraints',
    'CounterfactualAuditor': 'counterfactual_auditor',
    'CounterfactualScenario': 'counterfactual_auditor',
    'DimensionAssessment': 'assessment',
    'DriftAssessment': 'assessment',
    'EthicalConstraints': 'ethical_constraints',
    'EvidencePolarity': 'assessment',
    'FairnessEvaluator': 'fairness_evaluator',
    'RepresentationEncoder': 'learned_models',
    'ValueAlignmentScorer': 'learned_models',
    'ValueAuditor': 'value_embedding_model',
    'ValueDataset': 'value_embedding_model',
    'ValueEmbeddingModel': 'value_embedding_model',
    'ValueTrainer': 'value_embedding_model',
}

__all__ = list(_EXPORT_MODULES)


def __getattr__(name):
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
