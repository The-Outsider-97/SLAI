"""Host composition: a real journal, a real Governance core and a real multi-agent exchange."""
import time
import os
import tempfile
import unittest
from pathlib import Path

from src.communication import DeliveryError, RetryableDelivery, installed_communication, install_communication
from src.communication.communication_host import (CommunicationHost, CommunicationStartupError, HostSettings,
                                                  communication_host, start_communication, stop_communication)
from src.communication.communication_storage import CommunicationJournal

try:
    from src.agents.governance.classification_evidence import PrivacyClassifierAdapter
    from src.agents.governance.core import GovernanceCore
    from src.agents.governance.processing_context import DataClass, LawfulBasis, Operation
    from src.agents.privacy.data_id import DataID
    from tests.compliance._fixtures import make_activity
    UNAVAILABLE = None
except ImportError as exc:
    UNAVAILABLE = f'Governance/Privacy dependencies are not installed: {exc.name}'

PASSWORD = 'fixture-reader-passphrase-01'
ALL = dict(agents=['*'], sessions=['*'], kinds=['*'], classifications=['*'])
AGENTS = ('orchestrator', 'planning', 'specialist', 'provenance', 'application', 'runtime', 'Planner')


@unittest.skipIf(UNAVAILABLE, UNAVAILABLE or '')
class HostCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data_id = DataID()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.service = self.base / 'service'
        self.pin = CommunicationJournal.initialize(self.service)
        journal = CommunicationJournal(self.service, self.pin)
        journal.add_user('reader', PASSWORD, ALL)
        GovernanceCore.reset_shared()
        self.core = GovernanceCore(str(self.base / 'governance'), master_key=os.urandom(32))
        self.addCleanup(self.core.close)
        self.core.classification.attach_classifier(PrivacyClassifierAdapter(self.data_id))
        self.core.activities.register(make_activity(
            'act-host', basis=LawfulBasis.LEGITIMATE_INTERESTS, purposes=('agent_coordination', 'communication_access'),
            operations=(Operation.SHARE, Operation.STORE, Operation.RETRIEVE, Operation.PROCESS), recipients=AGENTS + ('communication_center', 'shared_memory.bus'),
            data_categories=(DataClass.PERSONAL, DataClass.NON_PERSONAL)), actor='test')
        self.addCleanup(stop_communication)
        self.addCleanup(install_communication, None)

    def settings(self, **changes):
        values = dict(mode='required', service_dir=str(self.service), trusted_root=self.pin, tenant_id='t1',
                      activity_id='act-host', destination_country='NL', agents=AGENTS)
        values.update(changes)
        return HostSettings(**values)

    def host(self, **changes):
        return CommunicationHost(self.settings(**changes), core=self.core)

    def stored(self):
        return CommunicationJournal(self.service, self.pin).view('reader', PASSWORD, order='asc', limit=200)['records']


class ModeTests(HostCase):
    def test_off_installs_nothing(self):
        host = self.host(mode='off')
        self.assertIsNone(host.start())
        self.assertIsNone(installed_communication())
        self.assertEqual(host.health()['state'], 'off')

    def test_required_installs_one_runtime_and_refuses_a_second(self):
        host = self.host()
        runtime = host.start()
        self.assertIs(installed_communication(), runtime)
        self.assertEqual(host.health()['state'], 'running')
        with self.assertRaises(CommunicationStartupError):
            host.start()
        with self.assertRaises(CommunicationStartupError):
            self.host().start()                        # a second host cannot install a parallel runtime
        host.stop()
        self.assertIsNone(installed_communication())

    def test_required_refuses_to_start_without_each_prerequisite(self):
        for changes in ({'service_dir': None}, {'trusted_root': None}, {'tenant_id': None}, {'activity_id': None},
                        {'activity_id': 'not-registered'}):
            with self.subTest(changes), self.assertRaises(CommunicationStartupError):
                self.host(**changes).start()
            self.assertIsNone(installed_communication())

    def test_required_refuses_without_an_identity_key(self):
        unkeyed = GovernanceCore(str(self.base / 'unkeyed'))
        self.addCleanup(unkeyed.close)
        with self.assertRaises(CommunicationStartupError):
            CommunicationHost(self.settings(), core=unkeyed).start()

    def test_a_wrong_root_pin_is_refused(self):
        with self.assertRaises(CommunicationStartupError):
            self.host(trusted_root='0' * len(self.pin)).start()

    def test_diagnostic_degrades_to_off_instead_of_failing(self):
        host = self.host(mode='diagnostic', activity_id='not-registered')
        self.assertIsNone(host.start())
        self.assertIsNone(installed_communication())
        self.assertEqual(host.health()['state'], 'degraded')

    def test_the_module_launcher_function_installs_and_stops(self):
        host = start_communication(self.settings(), core=self.core)
        self.assertIs(communication_host(), host)
        with self.assertRaises(CommunicationStartupError):
            start_communication(self.settings(), core=self.core)
        stop_communication()
        self.assertIsNone(installed_communication())

    def test_settings_come_from_config_and_the_environment_never_a_password(self):
        settings = HostSettings.from_mapping({'mode': 'diagnostic', 'tenant_id': 'a', 'password': 'x'},
                                             {'SLAI_COMMUNICATION_MODE': 'required', 'SLAI_COMM_TENANT': 'b'})
        self.assertEqual((settings.mode, settings.tenant_id), ('required', 'b'))
        with self.assertRaises(ValueError):
            HostSettings.from_mapping({'mode': 'maybe'}, {})


class WorkflowTests(HostCase):
    def test_a_multi_agent_workflow_is_governed_delivered_and_recorded(self):
        runtime = self.host().start()
        seen = []
        for name in ('planning', 'specialist', 'provenance'):
            runtime.register(name, lambda record, name=name: seen.append((name, record['kind'], record['sender'])))
        orchestrator = runtime.register('orchestrator')
        task = orchestrator.send('planning', 'task', {'goal': 'summarize the quarterly numbers'}, session_id='run-1',
                                 task_id='t-1', correlation_id='c-1')
        planning = runtime.endpoint('planning')
        step = planning.send('specialist', 'task', {'step': 'collect figures'}, session_id='run-1', task_id='t-1',
                             correlation_id='c-1')
        runtime.endpoint('specialist').send('provenance', 'event', {'result': 'figures collected'}, session_id='run-1',
                                            task_id='t-1', correlation_id='c-1')
        self.assertEqual([name for name, *_ in seen], ['planning', 'specialist', 'provenance'])
        records = self.stored()
        self.assertEqual([record['id'] for record in records[:2]], [task, step])
        self.assertTrue(all(record['correlation_id'] == 'c-1' for record in records))
        self.assertEqual(len(records), 3)

    def test_personal_data_is_sanitized_before_the_record_is_written(self):
        runtime = self.host().start()
        runtime.register('planning')
        runtime.register('orchestrator').send('planning', 'event', {'note': 'contact jan.devries@example.org'},
                                              session_id='run-2')
        self.assertNotIn('jan.devries@example.org', repr(self.stored()))

    def test_only_approved_names_get_an_endpoint(self):
        runtime = self.host().start()
        with self.assertRaises(PermissionError):
            runtime.register('intruder')
        runtime.register('planning')
        with self.assertRaises(PermissionError):
            runtime.register('planning')                      # no endpoint theft

    def test_a_revoked_agent_can_no_longer_send_and_queued_mail_is_reauthorized(self):
        host = self.host()
        runtime = host.start()
        receiver = runtime.register('planning')
        sender = runtime.register('orchestrator')
        sender.send('planning', 'event', {'a': 1}, session_id='run-3')
        host.revoke('orchestrator')
        with self.assertRaises(PermissionError):
            sender.send('planning', 'event', {'a': 2}, session_id='run-3')
        self.assertEqual(receiver.receive(), [])             # the queued message is checked again on consumption
        host.reinstate('orchestrator')

    def test_a_revoked_agent_is_handed_nothing_more_even_with_a_live_address(self):
        from src.communication.communication_integration import observe_execution, protect_message
        host = self.host()
        runtime = host.start()
        with observe_execution('planning', {}, caller='application'):
            pass                                              # the address now exists
        host.revoke('planning')
        before = len(self.stored())
        ran = []
        with self.assertRaises(PermissionError):
            with observe_execution('planning', {}, caller='application'):
                ran.append(True)
        self.assertEqual(ran, [])                             # refused before the agent ran, not only its answer withheld
        with self.assertRaises(PermissionError):
            protect_message('application', 'planning', 'request', {'text': 'private'}, session_id='run-r')
        with self.assertRaises(PermissionError):
            runtime.register('orchestrator').send('planning', 'event', {'a': 1}, session_id='run-r')
        self.assertEqual(len(self.stored()), before)          # nothing was recorded for it either
        host.reinstate('planning')
        with observe_execution('planning', {}, caller='application'):
            ran.append(True)
        self.assertEqual(ran, [True])

    def test_restart_recovers_undelivered_messages_without_duplicates(self):
        host = self.host()
        runtime = host.start()
        runtime.register('orchestrator')

        def unavailable(record):
            raise RetryableDelivery('recipient is down')          # known not to have acted

        runtime.register('planning', unavailable)
        with self.assertRaises(DeliveryError):
            runtime.endpoint('orchestrator').send('planning', 'event', {'a': 1}, session_id='run-4',
                                                  idempotency_key='k')
        got = []
        runtime = host.restart()
        runtime.register('orchestrator')
        runtime.register('planning', got.append)
        self.assertEqual(len(runtime.recover()['delivered']), 1)
        self.assertEqual(runtime.recover()['delivered'], [])
        self.assertEqual(len(got), 1)
        self.assertEqual(len(self.stored()), 1)


class SharedMemoryTests(HostCase):
    @staticmethod
    def delivered(received):
        """Subscribers are called from another thread."""
        until = time.monotonic() + 5
        while not received and time.monotonic() < until:
            time.sleep(0.005)
        return received

    def memory(self, **changes):
        from src.agents.collaborative.shared_memory import SharedMemory
        runtime = self.host(captured_channels=('agent.*',), **changes).start()
        memory = SharedMemory()
        self.addCleanup(memory.close) if hasattr(memory, 'close') else None
        return runtime, memory

    def test_a_designated_channel_is_recorded_once_sanitized_and_delivered_once(self):
        runtime, memory = self.memory()
        received = []
        memory.subscribe('agent.planning', received.append, once=False)
        count = memory.publish('agent.planning', {'note': 'contact jan.devries@example.org', 'n': 1})
        self.assertEqual(count, 1)
        self.assertEqual(len(self.delivered(received)), 1)
        records = self.stored()
        self.assertEqual(len(records), 1)
        self.assertNotIn('jan.devries@example.org', repr(records) + repr(received))
        self.assertEqual(records[0]['payload']['channel'], 'agent.planning')

    def test_telemetry_channels_are_not_recorded(self):
        runtime, memory = self.memory()
        memory.publish('task_events', {'event': 'task_started'})
        self.assertEqual(self.stored(), [])

    def test_a_subscriber_that_publishes_does_not_recurse_or_deadlock(self):
        runtime, memory = self.memory()
        memory.subscribe('agent.a', lambda value: memory.publish('agent.b', {'echo': value.get('n')}), once=False)
        memory.publish('agent.a', {'n': 1})
        until = time.monotonic() + 5
        while len(self.stored()) < 2 and time.monotonic() < until:
            time.sleep(0.01)
        self.assertEqual(len(self.stored()), 2)

    def test_required_mode_refuses_to_publish_when_the_record_cannot_be_written(self):
        from unittest import mock
        runtime, memory = self.memory()
        received = []
        memory.subscribe('agent.planning', received.append, once=False)
        with mock.patch.object(runtime.journal, 'append', side_effect=OSError('disk')):
            with self.assertRaises(OSError):
                memory.publish('agent.planning', {'n': 1})
        self.assertEqual(received, [])

    def test_nothing_changes_without_an_installed_runtime(self):
        from src.agents.collaborative.shared_memory import SharedMemory
        memory = SharedMemory()
        received = []
        memory.subscribe('agent.planning', received.append, once=False)
        memory.publish('agent.planning', {'n': 1})
        self.assertEqual(self.delivered(received), [{'n': 1}])


class ApplicationTests(HostCase):
    """An application launcher starts the host, then drives a real agent call through AgentHub."""

    class FakeAgent:
        name = 'Planner'

        def perform_task(self, payload):
            return {'status': 'ok', 'result': {'plan': 'p'}}

    def hub(self):
        from types import SimpleNamespace
        from applications.tools.agents import AgentHub, AgentSpec
        module = SimpleNamespace(Planner=lambda memory, _: self.FakeAgent())
        hub = AgentHub([AgentSpec('planner', 'Planner', 'planner', 'Planner')], importer=lambda name: module)
        hub._memory = object()
        return hub

    def environment(self):
        return {'SLAI_COMMUNICATION_MODE': 'required', 'SLAI_COMM_SERVICE_DIR': str(self.service),
                'SLAI_COMM_TRUSTED_ROOT': self.pin, 'SLAI_COMM_TENANT': 't1', 'SLAI_COMM_ACTIVITY': 'act-host',
                'SLAI_COMM_DESTINATION': 'NL', 'SLAI_GOVERNANCE_STATE': str(self.base / 'governance')}

    def test_required_launcher_records_an_application_to_agent_workflow(self):
        from unittest import mock
        from applications.tools.communication import start_for_application
        hub = self.hub()
        with mock.patch.dict(os.environ, self.environment()), \
                mock.patch('src.communication.communication_host._shared_core', return_value=self.core):
            host, notice = start_for_application(hub)
            self.addCleanup(host.stop)
            self.assertIsNone(notice)
            self.assertEqual(hub.call('planner', {'operation': 'plan'}), {'plan': 'p'})
        senders = {(record['sender'], record['recipient'], record['kind']) for record in self.stored()}
        self.assertIn(('application', 'Planner', 'task'), senders)
        self.assertIn(('Planner', 'application', 'response'), senders)

    def test_required_launcher_refuses_without_prerequisites(self):
        from unittest import mock
        from applications.tools.communication import start_for_application
        environment = dict(self.environment(), SLAI_COMM_ACTIVITY='missing')
        with mock.patch.dict(os.environ, environment), \
                mock.patch('src.communication.communication_host._shared_core', return_value=self.core):
            with self.assertRaises(CommunicationStartupError):
                start_for_application(self.hub())
        self.assertIsNone(installed_communication())

    def test_diagnostic_launcher_starts_the_application_with_a_notice(self):
        from unittest import mock
        from applications.tools.communication import start_for_application
        environment = dict(self.environment(), SLAI_COMMUNICATION_MODE='diagnostic', SLAI_COMM_ACTIVITY='missing')
        with mock.patch.dict(os.environ, environment), \
                mock.patch('src.communication.communication_host._shared_core', return_value=self.core):
            host, notice = start_for_application(self.hub())
        self.assertIsNone(host)
        self.assertIn('Protected communication is off', notice)

    def test_off_changes_nothing(self):
        from unittest import mock
        from applications.tools.communication import start_for_application
        with mock.patch.dict(os.environ, {'SLAI_COMMUNICATION_MODE': 'off'}):
            self.assertEqual(start_for_application(self.hub()), (None, None))


class OperatorPolicyTests(HostCase):
    def test_read_and_admin_policy_are_decided_by_governance(self):
        host = self.host()
        runtime = host.start()
        runtime.register('planning')
        runtime.register('orchestrator').send('planning', 'event', {'a': 1}, session_id='run-5')
        record = self.stored()[0]
        read = host.read_policy()
        self.assertIs(read('reader', record), True)
        self.assertIs(host.admin_policy()('admin', 'rotate', 'x'), True)
        host.stop()
        self.assertIs(read('reader', record), False)         # without a running host nothing is disclosed

    def test_an_activity_that_does_not_cover_retrieval_refuses_disclosure(self):
        self.core.activities.register(make_activity(
            'act-narrow', basis=LawfulBasis.LEGITIMATE_INTERESTS, purposes=('agent_coordination',),
            operations=(Operation.SHARE, Operation.STORE), recipients=AGENTS,
            data_categories=(DataClass.PERSONAL, DataClass.NON_PERSONAL)), actor='test')
        host = self.host(activity_id='act-narrow')
        runtime = host.start()
        runtime.register('planning')
        runtime.register('orchestrator').send('planning', 'event', {'a': 1}, session_id='run-6')
        self.assertIs(host.read_policy()('reader', self.stored()[0]), False)


class OperatorSurfaceTests(HostCase):
    """The Communication Center and the CLI use the same Governance policy as the runtime."""

    def shared_core(self):
        GovernanceCore.reset_shared()
        self.addCleanup(GovernanceCore.reset_shared)            # its databases lie in the temporary folder: Windows cannot remove that while they are open
        state = str(self.base / 'shared-governance')
        core = GovernanceCore.shared(state, master_key=os.urandom(32))
        core.classification.attach_classifier(PrivacyClassifierAdapter(self.data_id))
        return state, core

    def run_center(self, environment, **flags):
        from unittest import mock
        from applications.communication_center import app
        client = self.base / 'client'
        client.mkdir(exist_ok=True)
        (client / 'index.html').write_text('<!doctype html>')
        captured = {}

        def build(center, token, **kwargs):
            captured['center'] = center
            return mock.Mock(port=1)

        argv = ['--service-dir', str(self.service), '--trusted-root', self.pin, '--client-dir', str(client), '--no-browser']
        for key, value in flags.items():
            argv += ['--' + key.replace('_', '-'), value]
        with mock.patch.dict(os.environ, environment, clear=False), mock.patch.object(app, 'build_server', build), \
                mock.patch.object(app, 'listen', lambda factory, port, fallback=False: factory(port or 1)), \
                mock.patch.object(app, 'serve', lambda *a, **k: 0):
            code = app.main(argv)
        return code, captured.get('center')

    def environment(self, state, **extra):
        values = {'SLAI_COMMUNICATION_MODE': 'required', 'SLAI_COMM_TENANT': 't1', 'SLAI_COMM_ACTIVITY': 'act-host',
                  'SLAI_GOVERNANCE_STATE': state, 'SLAI_COMM_DESTINATION': 'NL'}
        values.update(extra)
        return values

    def register_in(self, core, activity='act-host', operations=(Operation.SHARE, Operation.STORE, Operation.RETRIEVE, Operation.PROCESS)):
        core.activities.register(make_activity(
            activity, basis=LawfulBasis.LEGITIMATE_INTERESTS, purposes=('agent_coordination', 'communication_access'),
            operations=operations, recipients=AGENTS + ('communication_center', 'communication_cli'),
            data_categories=(DataClass.PERSONAL, DataClass.NON_PERSONAL)), actor='test')

    def test_required_center_refuses_to_start_without_a_registered_activity(self):
        state, core = self.shared_core()
        code, center = self.run_center(self.environment(state))
        self.assertEqual((code, center), (1, None))

    def test_required_center_carries_governance_policy_and_never_falls_back_to_scope_only(self):
        state, core = self.shared_core()
        self.register_in(core)
        code, center = self.run_center(self.environment(state))
        self.assertEqual(code, 0)
        self.assertTrue(callable(center.authorize_read) and callable(center.governance))
        record = {'payload': {'a': 1}, 'sender': 'orchestrator', 'recipient': 'planning'}
        self.assertIs(center.authorize_read('reader', record), True)

    def test_the_center_policy_refuses_what_the_activity_does_not_cover(self):
        state, core = self.shared_core()
        self.register_in(core, operations=(Operation.SHARE, Operation.STORE))
        code, center = self.run_center(self.environment(state))
        self.assertEqual(code, 0)
        record = {'payload': {'a': 1}, 'sender': 'orchestrator', 'recipient': 'planning'}
        self.assertIs(center.authorize_read('reader', record), False)
        self.assertIs(center.governance('admin', 'rotate-keys', 'x'), False)

    def test_with_the_mode_off_the_center_is_unchanged(self):
        code, center = self.run_center({'SLAI_COMMUNICATION_MODE': 'off'})
        self.assertEqual(code, 0)
        self.assertIsNone(center.authorize_read)

    def test_cli_view_applies_governance_when_the_mode_is_on(self):
        from unittest import mock
        from src.communication import __main__ as cli
        state, core = self.shared_core()
        self.register_in(core, operations=(Operation.SHARE, Operation.STORE))     # retrieval is not covered
        host = CommunicationHost(self.settings(governance_state=state, activity_id='act-host'), core=core)
        runtime = host.start()
        runtime.register('planning')
        runtime.register('orchestrator').send('planning', 'event', {'a': 1}, session_id='cli')
        host.stop()
        printed = []
        env = self.environment(state)
        argv = ['--service-dir', str(self.service), '--trusted-root', self.pin, 'view', '--user', 'reader']
        with mock.patch.dict(os.environ, env), mock.patch.object(cli, '_hidden_input', return_value=PASSWORD), \
                mock.patch.object(cli, '_print', printed.append):
            self.assertEqual(cli.main(argv), 0)
        self.assertEqual(printed[0]['records'], [])
        self.assertEqual(len(self.stored()), 1)             # the record exists; the policy withheld it


if __name__ == '__main__':
    unittest.main()
