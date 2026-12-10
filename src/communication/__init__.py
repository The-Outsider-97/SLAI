"""SLAI native secure communication interfaces; storage is imported explicitly by trusted hosts."""
from .communication_manager import (AgentCommunication, AgentEndpoint, CommunicationRuntime, DeliveryError,
                                    DeliveryUncertain, RetryableDelivery, install_communication, installed_communication)

__all__ = ['AgentCommunication', 'AgentEndpoint', 'CommunicationRuntime', 'DeliveryError',
           'DeliveryUncertain', 'RetryableDelivery', 'install_communication', 'installed_communication',
           'SPT_SCOPES', 'artifact_reference', 'validate_artifact_reference']
from .communication_artifacts import (SPT_SCOPES, artifact_reference,
                                      validate_artifact_reference)
