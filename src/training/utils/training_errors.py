from __future__ import annotations

__version__ = "2.3.0"

from typing import Any, Mapping

from src.agents.base.utils.base_errors import BaseError, BaseErrorType # pyright: ignore[reportMissingImports]


class LLMProviderError(BaseError):
    error_type = BaseErrorType.RUNTIME
    default_code = ""
    default_severity = "medium"
    default_retryable = False
    default_category = "training"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        context: Mapping[str, Any] | None = None,
        cause: BaseException | None = None,
        retryable: bool | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {
            "code": code or self.default_code,
            "context": dict(context or {}),
            "cause": cause,
        }
        if retryable is not None:
            kwargs["retryable"] = retryable
        super().__init__(message, **kwargs)


class LLMProviderUnavailable(LLMProviderError):
    pass


class LLMProviderRateLimited(LLMProviderError):
    pass


class LLMProviderConfigurationError(LLMProviderError):
    """Disable unchanged credentials/model/endpoint until configuration changes."""


class LLMProviderQuotaError(LLMProviderError):
    pass


class LLMProviderRequestError(LLMProviderError):
    """Do not repeat an invalid or policy-rejected request across providers."""


class LLMProviderResponseError(LLMProviderError):
    pass


class DomainModelTrainingError(BaseError):
    """Domain surrogate / uncertainty training pipeline failure."""

    error_type = BaseErrorType.RUNTIME
    default_code = "domain_model_training_error"
    default_severity = "medium"
    default_retryable = False
    default_category = "training.domain_models"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        context: Mapping[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message,
            code=code or self.default_code,
            context=dict(context or {}),
            cause=cause,
        )


class DomainDatasetError(DomainModelTrainingError):
    """Records, splits or dataset manifests failed validation."""

    error_type = BaseErrorType.VALIDATION
    default_code = "domain_dataset_error"


class DomainPromotionError(DomainModelTrainingError):
    """A candidate did not satisfy the explicit promotion requirements."""

    error_type = BaseErrorType.VALIDATION
    default_code = "domain_promotion_error"


class DomainBudgetError(DomainModelTrainingError):
    """A declared time or resource budget was exhausted."""

    error_type = BaseErrorType.RESOURCE
    default_code = "domain_budget_error"


__all__ = [
    "LLMProviderError",
    "LLMProviderUnavailable",
    "LLMProviderRateLimited",
    "LLMProviderConfigurationError",
    "LLMProviderQuotaError",
    "LLMProviderRequestError",
    "LLMProviderResponseError",
    "DomainModelTrainingError",
    "DomainDatasetError",
    "DomainPromotionError",
    "DomainBudgetError",
]