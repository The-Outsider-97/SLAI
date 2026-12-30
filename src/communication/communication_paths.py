"""Inventory of the places SLAI code exchanges messages, and how each one relates to protected communication.

The inventory is data, not prose, so a test can hold it against the source tree. Classification (§5.1):
  message      agent-to-agent exchange that carries content: it must travel on the common contract
  effect       a controlled effect on something outside the process (network, mail, queue)
  telemetry    status or metrics events with no addressee; not agent messages
  local        in-process notification or computation
Status:
  covered      the path records protected communication (``via`` names the mechanism)
  designated   covered when the host lists the channel in ``communication.captured_channels``
  governed     leaves the process under Governance's effect boundary, not as an agent message
  exempt       does not carry agent messages; ``why`` says so
"""
from __future__ import annotations

from dataclasses import dataclass

PRIMITIVES = frozenset({'publish', 'broadcast', 'send_message', 'dispatch_task', 'notify'})


@dataclass(frozen=True)
class Path:
    file: str
    primitive: str
    classification: str
    status: str
    via: str = ''
    why: str = ''


_TELEMETRY = 'Status/event publication on a SharedMemory channel with no addressee.'
INVENTORY: tuple[Path, ...] = (
    Path('src/agents/collaborative_agent.py', 'send_message', 'message', 'covered', 'protect_message',
         'Project messages and hand-offs are recorded before the project store delivers them.'),
    Path('src/agents/collaborative/shared_memory.py', 'publish', 'message', 'designated', 'capture_publication',
         'SharedMemory.publish records channels the host designates, once, before subscribers run.'),
    Path('src/agents/collaborative/shared_memory.py', 'notify', 'local', 'exempt', why='Threading condition variable.'),
    Path('src/agents/collaborative/utils/collaborative_helpers.py', 'publish', 'message', 'designated',
         'capture_publication', 'Goes through SharedMemory.publish.'),
    Path('src/agents/orchestrator_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/orchestrator_agent.py', 'broadcast', 'telemetry', 'exempt',
         why='Orchestrator status broadcasts; task hand-offs are recorded by observe_execution.'),
    Path('src/agents/adaptive_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/animation_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/browser_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/execution_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/execution_agent.py', 'dispatch_task', 'local', 'exempt',
         why='Direct call into the agent object; the call is recorded by BaseAgent.perform_task.'),
    Path('src/agents/knowledge_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/knowledge/assurance/gateway.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/network_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/network/adapters/queue_adapter.py', 'publish', 'effect', 'governed', 'EffectBoundary',
         'External queue transport; leaves the process under the Governance effect boundary.'),
    Path('src/agents/privacy_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/provenance_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/qnn_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/quality/workflow_control.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/reader_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/reader_agent.py', 'notify', 'local', 'exempt', why='In-process callback notification.'),
    Path('src/agents/simulation_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/spatial_agent.py', 'publish', 'telemetry', 'exempt', why=_TELEMETRY),
    Path('src/agents/governance/core.py', 'notify', 'local', 'exempt', why='Reassessment trigger inside Governance.'),
    Path('src/agents/alignment/utils/human_oversight.py', 'send_message', 'effect', 'governed', 'EffectBoundary',
         'Mail to a human reviewer (SMTP).'),
    Path('src/agents/evaluation_agent.py', 'send_message', 'effect', 'governed', 'EffectBoundary',
         'Mail report (SMTP).'),
    Path('src/functions/email.py', 'send_message', 'effect', 'governed', 'EffectBoundary', 'Mail (SMTP).'),
    Path('applications/SciCal/scical/core/graphing/numeric.py', 'broadcast', 'local', 'exempt', why='NumPy array shapes (np.broadcast), not a message.'),
    Path('applications/slai_writer/mailer.py', 'send_message', 'effect', 'governed', 'EffectBoundary',
         'SLAI Writer account e-mail (SMTP); guarded as network_outbound before connecting.'),
    Path('applications/spt/api/smart.py', 'publish', 'local', 'exempt',
         why='SPT keeps an assistant proposal in its own process for the user to review; nothing is sent.'),
    Path('src/functions/transport.py', 'notify', 'local', 'exempt', why='Threading condition variable.'),
)
