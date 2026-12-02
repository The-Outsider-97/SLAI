"""Factory entry point for bounded, nonbinding strategic simulations."""

from .base_agent import BaseAgent
from .base.utils.main_config_loader import get_config_section, load_global_config
from .negotiation.negotiation_engine import NegotiationEngine
from .negotiation.utils.negotiation_errors import NegotiationUnavailable
from .negotiation.utils.negotiation_helpers import fields


class NegotiationAgent(BaseAgent):
    def __init__(self, shared_memory, agent_factory, config=None, **kwargs):
        super().__init__(shared_memory, agent_factory, config, **kwargs)
        settings = get_config_section("negotiation_agent", config=load_global_config())
        if settings.get("enabled") is not True:
            raise NegotiationUnavailable("Negotiation agent disabled")
        self._engine = NegotiationEngine(session_cap=settings.get("max_sessions"))

    @staticmethod
    def _preview(value, limit=300):
        return "[negotiation data redacted]"

    def perform_task(self, task_data):
        fields(task_data, ["operation", "payload"], ["governance_context"])
        return self._engine.dispatch(task_data["operation"], task_data["payload"])

    def alternative_execute(self, task_data, original_error=None):
        # Generic recovery guidance would process a rejected private task again.
        return {"status": "failed", "reason": "Negotiation operation rejected"}
