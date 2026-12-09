"""The central SLAI call sites (BaseAgent, AgentFactory, Orchestrator, Collaborative agent, AgentHub)."""
import unittest

from src.communication import CommunicationRuntime, install_communication
from tests.test_communication_integration import JournalCase

try:
    from applications.tools.agents import AgentHub
    from src.agents.agent_factory import AgentFactory
    from src.agents.autonomous_control_loop import AutonomousLoopConfig, FactoryAutonomousStages
    from src.agents.base_agent import BaseAgent, BaseStateError
    from src.agents.collaborative.project_coordination import ProjectCoordinationStore
    from src.agents.collaborative.shared_memory import SharedMemory
    from src.agents.collaborative_agent import CollaborativeAgent
    from src.agents.orchestrator_agent import OrchestratorAgent
    from src.agents.planning.workflow_runtime import AuthorizationContext
    UNAVAILABLE = None
except ImportError as exc:
    UNAVAILABLE = f'The agent stack is not installed: {exc.name}'
    BaseAgent = object


class ProbeAgent(BaseAgent):
    runs = 0

    def perform_task(self, task_data):
        type(self).runs += 1
        if task_data.get('fail'):
            return {'status': 'error', 'error': 'fixture failure'}
        return {'status': 'ok', 'result': {'echo': task_data.get('value')}}


class _Worker:
    def compute(self, value):
        return {'status': 'success', 'value': value}


@unittest.skipIf(UNAVAILABLE, UNAVAILABLE or '')
class CentralHookTests(JournalCase):
    def setUp(self):
        super().setUp()
        ProbeAgent.runs = 0

    def probe(self):
        factory = AgentFactory(config={'auto_register_default_agents': False, 'probe_torch_runtime': False,
                                       'discovery_enabled': False, 'publish_observability_events': False})
        self.addCleanup(factory.shutdown)
        return ProbeAgent(shared_memory=SharedMemory(), agent_factory=factory, config={'max_task_retries': 0})

    def test_base_agent_execution_is_recorded_without_content(self):
        agent = self.probe()
        self.assertEqual(agent.execute({'value': 'plain-fixture'})['status'], 'ok')
        self.assertEqual(self.stored(), [])          # no runtime installed: unchanged behaviour
        install_communication(self.runtime())
        agent.execute({'value': 'plain-fixture', 'session_id': 'sess'})
        agent.execute({'fail': True, 'session_id': 'sess'})
        records = self.stored()
        self.assertEqual([r['kind'] for r in records], ['task', 'response', 'task', 'response'])
        self.assertEqual([r['payload']['status'] for r in records[1::2]], ['completed', 'failed'])
        self.assertNotIn('plain-fixture', str(records))

    def test_base_agent_does_not_run_when_the_required_record_is_refused(self):
        agent = self.probe()
        install_communication(self.runtime(authorize=lambda record: False))
        with self.assertRaises(PermissionError):
            agent.execute({'value': 1})
        self.assertEqual(ProbeAgent.runs, 0)

    def test_agent_send_message_uses_its_own_identity_and_fails_closed(self):
        agent = self.probe()
        with self.assertRaises(BaseStateError):
            agent.send_message('beta', 'event', {}, session_id='s')
        runtime = self.runtime()
        runtime.register('beta')
        install_communication(runtime)
        agent.send_message('beta', 'event', {'n': 1}, session_id='s')
        [record] = self.stored()
        self.assertEqual(record['sender'], agent.name)

    def test_factory_gives_constructed_agents_an_address(self):
        runtime = self.runtime()
        install_communication(runtime)
        AgentFactory._register_communication(type('Named', (), {'name': 'LateAgent'})())
        AgentFactory._register_communication(type('Named', (), {'name': 'LateAgent'})())  # cached or rebuilt instance
        self.assertEqual(runtime.agents(), ['LateAgent'])

    def test_orchestrator_direct_delegation_is_recorded_once(self):
        class Factory:
            DEFAULT_AGENT_SPECS = {'worker': ()}
            def normalize_agent_type(self, name):
                return name
            def create(self, *args, **kwargs):
                return _Worker()

        owner = OrchestratorAgent.__new__(OrchestratorAgent)
        owner.agent_factory = Factory()
        owner.shared_memory = SharedMemory()
        owner.ttl_recycling = False
        owner.max_delegation_retries = 0
        owner.name = 'OrchestratorAgent'
        install_communication(self.runtime())
        self.assertEqual(owner._delegate_once('worker', 'compute', {'value': 3})['value'], 3)
        self.assertEqual([(r['sender'], r['recipient'], r['kind']) for r in self.stored()],
                         [('OrchestratorAgent', 'worker', 'task'), ('worker', 'OrchestratorAgent', 'response')])

    def test_project_message_is_sanitized_before_the_store_delivers_it(self):
        store = ProjectCoordinationStore(self.base / 'coordination.db')
        self.addCleanup(store.close)
        agent = CollaborativeAgent(shared_memory=None, agent_factory=None, project_store=store,
                                   config={'use_collaboration_manager': False, 'shared_memory_enabled': False,
                                           'publish_status': False})
        self.addCleanup(agent.shutdown)
        scopes = frozenset({'collaboration:join', 'collaboration:read', 'collaboration:message',
                            'collaboration:handoff'})
        alice, bob = AuthorizationContext('alice', 'p1', scopes), AuthorizationContext('bob', 'p1', scopes)
        agent.join_project(auth=alice, kind='agent')
        agent.join_project(auth=bob, kind='agent')

        def redact(record):
            record['payload']['content']['text'] = '[redacted]'
            return record

        install_communication(self.runtime(sanitize=redact))
        agent.send_agent_message('bob', 'REQUEST', {'text': 'sensitive-fixture'}, auth=alice, idempotency_key='k')
        agent.send_agent_message('bob', 'REQUEST', {'text': 'sensitive-fixture'}, auth=alice, idempotency_key='k')
        [delivered] = agent.agent_message_inbox(auth=bob)
        self.assertEqual(delivered['payload'], {'text': '[redacted]'})
        self.assertEqual(len(self.stored()), 1)

        install_communication(self.runtime(authorize=lambda record: False))
        with self.assertRaises(PermissionError):
            agent.send_agent_message('bob', 'REQUEST', {'text': 'other'}, auth=alice)
        self.assertEqual(len(agent.agent_message_inbox(auth=bob)), 1)   # refused means not delivered

    def test_handoff_lifecycle_is_recorded(self):
        store = ProjectCoordinationStore(self.base / 'coordination.db')
        self.addCleanup(store.close)
        agent = CollaborativeAgent(shared_memory=None, agent_factory=None, project_store=store,
                                   config={'use_collaboration_manager': False, 'shared_memory_enabled': False,
                                           'publish_status': False})
        self.addCleanup(agent.shutdown)
        scopes = frozenset({'collaboration:join', 'collaboration:read', 'collaboration:handoff'})
        alice, bob = AuthorizationContext('alice', 'p1', scopes), AuthorizationContext('bob', 'p1', scopes)
        agent.join_project(auth=alice, kind='agent')
        agent.join_project(auth=bob, kind='agent')
        install_communication(self.runtime())
        handoff = agent.prepare_agent_handoff('bob', 'task-1', 'review', 'check-output', auth=alice)
        agent.transition_agent_handoff(handoff['handoff_id'], 'accept', auth=bob)
        self.assertEqual([(r['sender'], r['recipient'], r['payload']['message_type']) for r in self.stored()],
                         [('alice', 'bob', 'HANDOFF'), ('bob', 'alice', 'HANDOFF_ACCEPT')])

    def test_application_hub_call_is_recorded(self):
        class Hubbed:
            name = 'HubbedAgent'

            def perform_task(self, payload):
                return {'status': 'ok', 'result': 5}

        hub = AgentHub([])
        hub.require = lambda key: Hubbed()
        hub.specs = {'h': type('Spec', (), {'label': 'Hubbed'})()}
        install_communication(self.runtime())
        self.assertEqual(hub.call('h', {'operation': 'op'}), 5)
        self.assertEqual([(r['sender'], r['recipient']) for r in self.stored()],
                         [('application', 'HubbedAgent'), ('HubbedAgent', 'application')])

    def test_application_direct_component_call_is_recorded(self):
        hub = AgentHub([])
        with hub.timed('Reader Agent', 'parse'):
            pass
        self.assertEqual(self.stored(), [])          # no runtime installed: unchanged behaviour
        install_communication(self.runtime())
        with hub.timed('Reader Agent', 'parse') as call:
            call['ok'] = False
        records = self.stored()
        self.assertEqual([(r['sender'], r['recipient']) for r in records],
                         [('application', 'ReaderAgent'), ('ReaderAgent', 'application')])
        self.assertEqual(records[-1]['payload']['status'], 'failed')
        self.assertEqual([row['ok'] for row in hub.calls], [False, True][::-1])

    def test_autonomous_control_loop_calls_are_recorded_under_the_run(self):
        calls = []

        class Reasoner:
            name = 'ReasoningAgent'

            def perform_task(self, task):
                calls.append(task['problem'])
                return {'status': 'success', 'confidence': 0.9}

        class Factory:
            def create(self, name, **kwargs):
                return Reasoner()

        stages = FactoryAutonomousStages(Factory(), None, AutonomousLoopConfig())
        payload = {'run_id': 'autonomy:fixture', 'goal': {'objective': 'objective-fixture'}}
        stages.stage_mapping()['reason'](payload)
        self.assertEqual(self.stored(), [])          # no runtime installed: unchanged behaviour
        install_communication(self.runtime())
        stages.stage_mapping()['reason'](payload)
        records = self.stored()
        self.assertEqual([(r['sender'], r['recipient'], r['session_id']) for r in records],
                         [('runtime', 'ReasoningAgent', 'autonomy:fixture'),
                          ('ReasoningAgent', 'runtime', 'autonomy:fixture')])
        self.assertNotIn('objective-fixture', str(records))

        install_communication(self.runtime(authorize=lambda record: False))
        with self.assertRaises(PermissionError):
            stages.stage_mapping()['reason'](payload)
        self.assertEqual(len(calls), 2)              # refused record: the agent was not called


if __name__ == '__main__':
    unittest.main()
