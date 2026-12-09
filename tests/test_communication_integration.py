"""Communication against the real Governance core, Privacy detector, SLDC journal and SLAI call sites."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.communication import CommunicationRuntime, DeliveryError, RetryableDelivery, install_communication
from src.communication.communication_integration import (GovernanceCommunication, PrivacySanitizer, RecordingFailed,
                                                         asset_reference, governed_runtime, observe_execution,
                                                         protect_message, safe_identifier, verify_asset)
from src.communication.communication_storage import CommunicationJournal

PASSWORD = 'fixture-reader-passphrase-01'
ALL = dict(agents=['*'], sessions=['*'], kinds=['*'], classifications=['*'])
AGENTS = ('alpha', 'beta', 'runtime', 'application', 'Worker')


class JournalCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.directory = self.base / 'service'
        self.pin = CommunicationJournal.initialize(self.directory)
        self.journal = CommunicationJournal(self.directory, self.pin)
        self.journal.add_user('reader', PASSWORD, ALL)
        self.addCleanup(install_communication, None)

    def stored(self, **filters):
        return self.journal.view('reader', PASSWORD, order='asc', limit=200, **filters)['records']

    def runtime(self, **kwargs):
        kwargs.setdefault('authorize', lambda record: True)
        kwargs.setdefault('sanitize', lambda record: record)
        kwargs.setdefault('retry_delay', 0)
        return CommunicationRuntime(self.journal, **kwargs)


class RuntimeDeliveryTests(JournalCase):
    def test_request_response_acknowledgment_and_idempotent_send(self):
        runtime = self.runtime()
        alpha = runtime.register('alpha')
        beta = runtime.register('beta')
        first = alpha.send('beta', 'request', {'n': 1}, session_id='s', idempotency_key='job-1')
        again = alpha.send('beta', 'request', {'n': 1}, session_id='s', idempotency_key='job-1')
        self.assertEqual(first, again)
        inbox = beta.receive()
        self.assertEqual([m['id'] for m in inbox], [first])
        with self.assertRaises(KeyError):
            alpha.acknowledge(first)   # not in the sender's inbox
        beta.acknowledge(first)
        self.assertEqual(beta.receive(), [])
        self.assertEqual(self.journal.delivery_state(first)['delivery'], 'acknowledged')
        with self.assertRaises(ValueError):
            alpha.send('beta', 'request', {'n': 2}, session_id='s', idempotency_key='job-1')
        self.assertEqual(len(self.stored()), 1)

    def test_handler_retries_are_bounded_and_only_when_declared_safe(self):
        runtime = self.runtime(max_attempts=3)
        calls = []

        def flaky(record):
            calls.append(record['id'])
            if len(calls) < 3:
                raise RetryableDelivery('not processed')

        runtime.register('beta', flaky)
        alpha = runtime.register('alpha')
        message = alpha.send('beta', 'event', {'n': 1}, session_id='s')
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.journal.delivery_state(message)['delivery'], 'acknowledged')

        def broken(record):
            calls.append(record['id'])
            raise ValueError('side effects unknown')

        calls.clear()
        runtime.register('gamma', broken)
        with self.assertRaises(DeliveryError) as error:
            alpha.send('gamma', 'event', {'n': 1}, session_id='s')
        self.assertEqual(len(calls), 1)   # an unknown failure is never repeated
        self.assertEqual(self.journal.delivery_state(error.exception.message_id)['delivery'], 'uncertain')

    def test_recorded_but_undelivered_messages_are_recovered_after_restart(self):
        runtime = self.runtime(max_attempts=1)
        alpha = runtime.register('alpha')

        def unavailable(record):
            raise RetryableDelivery('down')

        runtime.register('beta', unavailable)
        with self.assertRaises(DeliveryError) as error:
            alpha.send('beta', 'event', {'n': 7}, session_id='s')
        message = error.exception.message_id

        restarted = CommunicationRuntime(CommunicationJournal(self.directory, self.pin),
                                         authorize=lambda r: True, sanitize=lambda r: r, retry_delay=0)
        restarted.register('alpha')
        received = []
        restarted.register('beta', received.append)
        result = restarted.recover()
        self.assertEqual([r['id'] for r in received], [message], result)
        self.assertEqual(restarted.recover()['delivered'], [])

    def test_every_message_type_sent_by_slai_engines_is_accepted(self):
        runtime = self.runtime()
        runtime.register('beta')
        alpha = runtime.register('alpha')
        # ExperimentationEngine.handoff and NegotiationEngine's configured offer kinds
        for kind in ('experiment_evidence', 'request', 'response', 'event', 'task', 'transaction'):
            alpha.send('beta', kind, {'type': 'fixture'}, session_id='s', classification='confidential')
        self.assertEqual(len(self.stored()), 6)

    def test_retry_after_an_append_interrupted_before_its_ledger_entry(self):
        for method in ('send', 'record'):
            with self.subTest(method=method):
                key = {'idempotency_key': 'k'} if method == 'send' else {'dedupe_key': 'r'}
                runtime = self.runtime()
                runtime.register('beta')
                alpha = runtime.register('alpha')
                with patch.object(self.journal, '_audit', side_effect=OSError('interrupted')), self.assertRaises(OSError):
                    getattr(alpha, method)('beta', 'event', {'m': method}, session_id='s', **key)
                before = len(self.stored())
                with self.assertRaises((FileExistsError, ValueError)):       # same key, different content
                    getattr(alpha, method)('beta', 'event', {'m': 'other'}, session_id='s', **key)
                result = getattr(alpha, method)('beta', 'event', {'m': method}, session_id='s', **key)
                self.assertEqual(len(self.stored()), before + 1)
                identifier = result if method == 'send' else result['id']
                self.assertEqual(self.stored()[-1]['id'], identifier)
                if method == 'send':
                    self.assertEqual([m['id'] for m in runtime.endpoint('beta').receive()], [identifier])
                self.assertEqual(self.journal.verify()['orphans'], [])

    def test_unknown_and_duplicate_identities_are_refused(self):
        runtime = self.runtime()
        alpha = runtime.register('alpha')
        with self.assertRaises(PermissionError):
            alpha.send('nobody', 'event', {}, session_id='s')
        with self.assertRaises((PermissionError, ValueError)):
            runtime.register('alpha')
        self.assertEqual(self.stored(), [])

    def test_denied_authorization_leaves_no_record_and_no_delivery(self):
        received = []
        runtime = self.runtime(authorize=lambda record: False)
        runtime.register('beta', received.append)
        alpha = runtime.register('alpha')
        with self.assertRaises(PermissionError):
            alpha.send('beta', 'event', {'n': 1}, session_id='s')
        self.assertEqual((received, self.stored()), ([], []))


class ExecutionRecordTests(JournalCase):
    def test_no_runtime_means_no_behaviour_change(self):
        with observe_execution('Worker', {'task_id': 't'}):
            pass
        self.assertEqual(protect_message('alpha', 'beta', 'REQUEST', {'a': 1}, session_id='p'), {'a': 1})
        self.assertEqual(self.stored(), [])

    def test_task_and_response_metadata_without_content_and_nested_correlation(self):
        install_communication(self.runtime())
        with observe_execution('alpha', {'session_id': 'sess', 'task_id': 't-1', 'secret_plan': 'zebra'}):
            with observe_execution('beta', {}) as inner:
                inner.failed()
        records = self.stored()
        self.assertEqual([(r['sender'], r['recipient'], r['kind']) for r in records],
                         [('runtime', 'alpha', 'task'), ('alpha', 'beta', 'task'),
                          ('beta', 'alpha', 'response'), ('alpha', 'runtime', 'response')])
        self.assertEqual({r['session_id'] for r in records}, {'sess'})
        self.assertEqual(records[0]['task_id'], 't-1')
        self.assertEqual(records[2]['payload']['status'], 'failed')
        self.assertNotIn('zebra', str(records))

    def test_required_records_fail_closed_and_best_effort_does_not(self):
        runtime = self.runtime(authorize=lambda record: False)
        install_communication(runtime)
        ran = []
        with self.assertRaises(PermissionError):
            with observe_execution('Worker', {}):
                ran.append(True)
        self.assertEqual(ran, [])
        runtime.execution_records = 'best_effort'
        with observe_execution('Worker', {}):
            ran.append(True)
        self.assertEqual(ran, [True])

    def test_unrecordable_outcome_withholds_the_result(self):
        calls = []
        runtime = self.runtime(authorize=lambda record: calls.append(record) or len(calls) < 2)
        install_communication(runtime)
        with self.assertRaises(RecordingFailed):
            with observe_execution('Worker', {}):
                pass

    def test_project_messages_are_recorded_first_and_deduplicated(self):
        install_communication(self.runtime())
        for _ in range(2):
            content = protect_message('alpha', 'beta', 'REQUEST', {'a': 1}, session_id='proj', dedupe_key='k1')
        self.assertEqual(content, {'a': 1})
        records = self.stored()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]['payload'], {'message_type': 'REQUEST', 'content': {'a': 1}})
        with self.assertRaises(ValueError):
            protect_message('alpha', 'beta', 'REQUEST', {'a': 2}, session_id='proj', dedupe_key='k1')

    def test_identifiers_are_mapped_stably(self):
        self.assertEqual(safe_identifier('task-1'), 'task-1')
        self.assertEqual(safe_identifier('has space'), safe_identifier('has space'))
        self.assertNotEqual(safe_identifier('has space'), safe_identifier('has  space'))

    def test_asset_reference_detects_change(self):
        path = self.base / 'scene.sgeo'
        path.write_bytes(os.urandom(3 << 20))
        reference = asset_reference(path)
        self.assertEqual(reference['asset_ref']['format'], 'sgeo')
        self.assertTrue(verify_asset(reference, path))
        path.write_bytes(b'changed')
        self.assertFalse(verify_asset(reference, path))


try:
    from src.agents.governance.classification_evidence import PrivacyClassifierAdapter
    from src.agents.governance.core import GovernanceCore
    from src.agents.governance.processing_context import DataClass, LawfulBasis, Operation
    from src.agents.privacy.data_id import DataID
    from tests.compliance._fixtures import make_activity
    UNAVAILABLE = None
except ImportError as exc:   # the dependency-light communication CI job does not install the agent stack
    UNAVAILABLE = f'Governance/Privacy dependencies are not installed: {exc.name}'


@unittest.skipIf(UNAVAILABLE, UNAVAILABLE or '')
class GovernedCommunicationTests(JournalCase):
    @classmethod
    def setUpClass(cls):
        cls.data_id = DataID()

    def setUp(self):
        super().setUp()
        GovernanceCore.reset_shared()
        self.core = GovernanceCore(str(self.base / 'governance'), master_key=os.urandom(32))
        self.addCleanup(self.core.close)
        self.core.classification.attach_classifier(PrivacyClassifierAdapter(self.data_id))
        self.revoked_identities = set()

    def register_activity(self):
        self.core.activities.register(make_activity(
            'act-comm', basis=LawfulBasis.LEGITIMATE_INTERESTS, purposes=('agent_coordination',),
            operations=(Operation.SHARE, Operation.STORE), recipients=AGENTS,
            data_categories=(DataClass.PERSONAL,)), actor='test')

    def identity(self, agent, principal=None):
        if agent in self.revoked_identities:
            return None
        token = self.core.identity.issue(principal or f'agent:{agent}', 't1', actor_type='agent', ttl_seconds=60)
        return self.core.identity.verify(token)

    def governed(self, **kwargs):
        kwargs.setdefault('identity_for', self.identity)
        kwargs.setdefault('activity_id', 'act-comm')
        kwargs.setdefault('destination_country', 'NL')
        runtime = governed_runtime(self.journal, self.core, tenant_id='t1',
                                   sanitizer=PrivacySanitizer(self.data_id), **kwargs)
        self.inbox = []
        runtime.register('beta', self.inbox.append)
        return runtime, runtime.register('alpha')

    def test_allowed_message_is_sanitized_classified_and_delivered(self):
        self.register_activity()
        _, alpha = self.governed()
        alpha.send('beta', 'event', {'contact': 'jane.doe@example.com', 'n': 1}, session_id='s')
        [record] = self.stored()
        self.assertNotIn('jane.doe', str(record))
        self.assertIn(record['classification'], ('confidential', 'restricted'))
        self.assertEqual(self.inbox[0]['payload'], record['payload'])

    def test_without_registered_activity_personal_or_unclassified_content_is_refused(self):
        _, alpha = self.governed(activity_id=None)
        with self.assertRaises(PermissionError) as error:
            alpha.send('beta', 'event', {'note': 'please review step two'}, session_id='s')
        self.assertIn('Governance refused', str(error.exception))
        self.assertEqual((self.inbox, self.stored()), ([], []))

    def test_recipient_outside_the_activity_is_refused(self):
        self.register_activity()
        runtime, alpha = self.governed()
        runtime.register('outsider', self.inbox.append)
        with self.assertRaises(PermissionError):
            alpha.send('outsider', 'event', {'note': 'hello'}, session_id='s')
        self.assertEqual(self.stored(), [])

    def test_impersonated_or_unverified_sender_is_refused(self):
        self.register_activity()
        _, alpha = self.governed(identity_for=lambda agent: self.identity(agent, principal='agent:beta'))
        with self.assertRaises(PermissionError):
            alpha.send('beta', 'event', {'n': 1}, session_id='s')
        _, alpha = self.governed(identity_for=lambda agent: None)
        with self.assertRaises(PermissionError):
            alpha.send('beta', 'event', {'n': 1}, session_id='s')
        self.assertEqual(self.stored(), [])

    def test_authorization_revoked_between_record_and_delivery_stops_delivery(self):
        self.register_activity()
        runtime, alpha = self.governed()
        original = self.journal.append

        def append_then_revoke(record, **kwargs):
            result = original(record, **kwargs)
            from src.agents.governance.effect_boundary import current_scope
            self.core.reassessment.terminate(current_scope().auth_id, 'revoked by test')
            return result

        self.journal.append = append_then_revoke
        with self.assertRaises(DeliveryError) as error:
            alpha.send('beta', 'event', {'n': 1}, session_id='s')
        self.assertIsInstance(error.exception.__cause__, PermissionError)
        self.assertEqual(self.inbox, [])
        self.assertEqual(self.journal.delivery_state(error.exception.message_id)['delivery'], 'not_dispatched')

    def test_authorize_outside_its_scope_is_false(self):
        self.register_activity()
        policy = GovernanceCommunication(self.core, tenant_id='t1', identity_for=self.identity,
                                         activity_id='act-comm', destination_country='NL')
        from src.communication.communication_types import new_message
        record = new_message('alpha', 'beta', 'event', {'n': 1}, session_id='s')
        self.assertFalse(policy.authorize(record))
        with policy.scope(record):
            self.assertTrue(policy.authorize(record))
            self.assertFalse(policy.authorize(dict(record, payload={'n': 2})))
            self.assertFalse(policy.authorize(dict(record, recipient='Worker')))

    def test_execution_records_pass_real_governance(self):
        self.register_activity()
        runtime, _ = self.governed()
        install_communication(runtime)
        with observe_execution('Worker', {'session_id': 's9'}):
            pass
        self.assertEqual([r['kind'] for r in self.stored()], ['task', 'response'])


try:
    from src.integrations.lstp_adapter import packet_to_mapping  # noqa: F401  (needs the LSTP submodule)
    NO_LSTP = None
except ImportError as exc:
    NO_LSTP = f'LSTP is not available: {exc.name}'


@unittest.skipIf(NO_LSTP, NO_LSTP or '')
class LstpPayloadTests(JournalCase):
    def test_lstp_packet_round_trips_through_a_protected_message(self):
        from lstp import canonical_dumps
        from src.communication.communication_integration import lstp_packet, lstp_payload
        from src.integrations.lstp_adapter import validate_json_packet
        source = next(Path(os.environ['LSTP_EXAMPLES']).rglob('*.json')) if os.environ.get('LSTP_EXAMPLES') else None
        if source is None:
            self.skipTest('set LSTP_EXAMPLES to a directory of canonical LSTP packets')
        packet = validate_json_packet(source.read_text(encoding='utf-8'))
        received = []
        runtime = self.runtime()
        runtime.register('beta', received.append)
        runtime.register('alpha').send('beta', 'request', lstp_payload(packet), session_id='s')
        self.assertEqual(canonical_dumps(lstp_packet(received[0]['payload'])), canonical_dumps(packet))


if __name__ == '__main__':
    unittest.main()
