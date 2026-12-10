"""The durable delivery state machine on the real SLDC journal: claims, leases, fencing and uncertain outcomes."""
import threading
import time
import unittest
from unittest.mock import patch

from src.communication import CommunicationRuntime, DeliveryError, RetryableDelivery
from src.communication.communication_manager import DeliveryUncertain
from src.communication.communication_storage import CommunicationJournal
from tests.test_communication_integration import JournalCase


class DeliveryStateMachineTests(JournalCase):
    def state(self, message_id):
        return self.journal.delivery_state(message_id)['delivery']

    def failed_first(self, runtime, *, key='k'):
        """A recorded message whose first delivery failed with a retryable error."""
        alpha = runtime.register('alpha')
        calls = []

        def handler(record):
            calls.append(record['id'])
            if len(calls) == 1:
                raise RetryableDelivery('down')

        runtime.register('beta', handler)
        with self.assertRaises(DeliveryError) as error:
            alpha.send('beta', 'event', {'n': 1}, session_id='s', idempotency_key=key)
        return error.exception.message_id, calls

    def test_concurrent_recovery_dispatches_a_message_once(self):
        runtime = self.runtime(max_attempts=1)
        message, calls = self.failed_first(runtime)
        entered, release = threading.Event(), threading.Event()

        def slow(record):
            calls.append(record['id'])
            entered.set()
            release.wait(5)

        runtime._agents['beta'].handler = slow
        first = threading.Thread(target=runtime.recover)
        first.start()
        self.assertTrue(entered.wait(5))
        second = runtime.recover()               # a second worker while the first is still in flight
        release.set()
        first.join(5)
        self.assertEqual(calls, [message, message])           # the failed attempt, then exactly one more
        self.assertNotIn(message, second['delivered'])
        self.assertEqual(self.state(message), 'acknowledged')

    def test_a_repeated_submission_during_dispatch_does_not_dispatch_again(self):
        runtime = self.runtime()
        alpha = runtime.register('alpha')
        entered, release, calls = threading.Event(), threading.Event(), []

        def slow(record):
            calls.append(record['id'])
            entered.set()
            release.wait(5)

        runtime.register('beta', slow)
        sender = threading.Thread(target=lambda: alpha.send('beta', 'event', {'n': 1}, session_id='s',
                                                            idempotency_key='k'))
        sender.start()
        self.assertTrue(entered.wait(5))
        again = alpha.send('beta', 'event', {'n': 1}, session_id='s', idempotency_key='k')
        release.set()
        sender.join(5)
        self.assertEqual(calls, [again])
        self.assertEqual(len(self.stored()), 1)

    def test_outcome_recording_failure_after_the_effect_is_uncertain_and_never_redelivered_blindly(self):
        runtime = self.runtime()
        alpha = runtime.register('alpha')
        calls = []
        runtime.register('beta', lambda record: calls.append(record['id']))
        original = self.journal.audit_delivery

        def fail_outcome(record, status, **kwargs):
            if status in ('acknowledged', 'returned'):
                raise OSError('disk full')
            return original(record, status, **kwargs)

        with patch.object(self.journal, 'audit_delivery', side_effect=fail_outcome):
            with self.assertRaises(DeliveryUncertain) as error:
                alpha.send('beta', 'event', {'n': 1}, session_id='s', idempotency_key='k')
        message = error.exception.message_id
        self.assertEqual(calls, [message])
        self.assertEqual(self.state(message), 'uncertain')
        with self.assertRaises(DeliveryUncertain):                # the effect may have happened: not repeated blindly
            alpha.send('beta', 'event', {'n': 1}, session_id='s', idempotency_key='k')
        self.assertEqual(runtime.recover()['delivered'], [])
        self.assertEqual(calls, [message])
        runtime.reconcile(message, 'acknowledged', resolver='operator', note='confirmed by the recipient')
        self.assertEqual(self.state(message), 'acknowledged')
        self.assertEqual(alpha.send('beta', 'event', {'n': 1}, session_id='s', idempotency_key='k'), message)
        self.assertEqual(calls, [message])

    def test_an_idempotent_recipient_is_redelivered_after_an_uncertain_outcome(self):
        runtime = self.runtime()
        alpha = runtime.register('alpha')
        calls = []
        runtime.register('beta', lambda record: calls.append(record['id']), idempotent=True)
        original = self.journal.audit_delivery

        def fail_outcome(record, status, **kwargs):
            if status in ('acknowledged', 'returned'):
                raise OSError('disk full')
            return original(record, status, **kwargs)

        with patch.object(self.journal, 'audit_delivery', side_effect=fail_outcome):
            with self.assertRaises(DeliveryUncertain) as error:
                alpha.send('beta', 'event', {'n': 1}, session_id='s', idempotency_key='k')
        message = error.exception.message_id
        self.assertEqual(runtime.recover()['delivered'], [message])
        self.assertEqual(calls, [message, message])
        self.assertEqual(self.state(message), 'acknowledged')

    def test_a_stale_lease_cannot_record_an_outcome(self):
        runtime = self.runtime(max_attempts=1)
        message, _ = self.failed_first(runtime)
        record = self.journal.read_committed(message, purpose='test')
        first = self.journal.claim_delivery(message, {'id': 'a' * 32, 'holder': 'w1', 'seconds': 1}, idempotent=False)
        with patch('src.communication.communication_storage.time.time', return_value=time.time() + 3600):
            second = self.journal.claim_delivery(message, {'id': 'b' * 32, 'holder': 'w2', 'seconds': 60},
                                                 idempotent=True)       # the first worker is presumed gone
        self.assertEqual((first, second), ('a' * 32, 'b' * 32))
        with self.assertRaises(PermissionError):
            self.journal.audit_delivery(record, 'acknowledged', lease_id=first)
        self.assertEqual(self.state(message), 'intent')
        self.journal.audit_delivery(record, 'acknowledged', lease_id=second)
        self.assertEqual(self.state(message), 'acknowledged')

    def test_transitions_out_of_final_states_are_refused(self):
        runtime = self.runtime()
        alpha = runtime.register('alpha')
        runtime.register('beta', lambda record: None)
        message = alpha.send('beta', 'event', {'n': 1}, session_id='s')
        self.assertEqual(self.state(message), 'acknowledged')
        for status in ('intent', 'not_dispatched', 'uncertain', 'failed'):
            with self.subTest(status=status), self.assertRaises(PermissionError):
                self.journal.audit_delivery(self.stored()[0], status)
        with self.assertRaises(PermissionError):
            self.journal.claim_delivery(message, {'id': 'c' * 32, 'holder': 'w', 'seconds': 5}, idempotent=True)

    def test_attempts_are_bounded_across_restarts(self):
        runtime = self.runtime(max_attempts=1, max_total_attempts=2)
        alpha = runtime.register('alpha')
        runtime.register('beta', lambda record: (_ for _ in ()).throw(RetryableDelivery('down')))
        with self.assertRaises(DeliveryError) as error:
            alpha.send('beta', 'event', {'n': 1}, session_id='s', idempotency_key='k')
        message = error.exception.message_id
        for _ in range(3):
            restarted = CommunicationRuntime(CommunicationJournal(self.directory, self.pin), authorize=lambda r: True,
                                             sanitize=lambda r: r, retry_delay=0, max_attempts=1, max_total_attempts=2)
            restarted.register('alpha')
            restarted.register('beta', lambda record: (_ for _ in ()).throw(RetryableDelivery('down')))
            restarted.recover()
        self.assertEqual(self.state(message), 'failed')
        self.assertEqual(self.journal.delivery_state(message)['attempts'], 2)
        with self.assertRaises(DeliveryError):                    # a terminal failure is not retried by resubmission
            alpha.send('beta', 'event', {'n': 1}, session_id='s', idempotency_key='k')
        self.assertEqual(self.journal.delivery_state(message)['attempts'], 2)

    def test_a_repeated_key_with_changed_context_is_rejected_and_a_previous_result_stays_authorized(self):
        allowed = {'now': True}
        runtime = self.runtime(authorize=lambda record: allowed['now'])
        alpha = runtime.register('alpha')
        runtime.register('beta', lambda record: None)
        message = alpha.send('beta', 'event', {'n': 1}, session_id='s', task_id='t1', idempotency_key='k')
        for change in ({'session_id': 'other'}, {'task_id': 't2'}, {'correlation_id': 'c9'}, {'classification': 'confidential'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                alpha.send('beta', 'event', {'n': 1}, **{'session_id': 's', 'task_id': 't1', **change},
                           idempotency_key='k')
        allowed['now'] = False                                    # policy changed: the old result is not handed out
        with self.assertRaises(PermissionError):
            alpha.send('beta', 'event', {'n': 1}, session_id='s', task_id='t1', idempotency_key='k')
        allowed['now'] = True
        self.assertEqual(alpha.send('beta', 'event', {'n': 1}, session_id='s', task_id='t1', idempotency_key='k'),
                         message)

    def test_a_queued_message_is_authorized_again_when_it_is_consumed(self):
        allowed = {'now': True}
        runtime = self.runtime(authorize=lambda record: allowed['now'])
        alpha, beta = runtime.register('alpha'), runtime.register('beta')
        message = alpha.send('beta', 'event', {'n': 1}, session_id='s')
        self.assertEqual(self.state(message), 'queued')
        allowed['now'] = False                                    # revoked after queueing
        self.assertEqual(beta.receive(), [])
        self.assertEqual(self.state(message), 'quarantined')
        with self.assertRaises(KeyError):
            beta.acknowledge(message)
        allowed['now'] = True
        self.assertEqual(beta.receive(), [])                      # quarantined is not released by a later allow

    def test_a_process_that_died_after_claiming_is_reconciled_only_after_its_lease_expires(self):
        runtime = self.runtime()
        alpha = runtime.register('alpha')
        runtime.register('beta', lambda record: None)
        def die(record):
            raise SystemExit                                      # the process dies mid-delivery

        runtime._agents['beta'].handler = die
        with self.assertRaises(SystemExit):
            alpha.send('beta', 'event', {'n': 1}, session_id='s', idempotency_key='k')
        message = self.stored()[0]['id']
        self.assertEqual(self.state(message), 'intent')
        restarted = CommunicationRuntime(CommunicationJournal(self.directory, self.pin), authorize=lambda r: True,
                                         sanitize=lambda r: r, retry_delay=0)
        restarted.register('alpha')
        calls = []
        restarted.register('beta', lambda record: calls.append(record['id']))
        self.assertEqual(restarted.recover()['delivered'], [])                # lease still live
        with patch('src.communication.communication_storage.time.time', return_value=time.time() + 3600):
            report = restarted.recover()
        self.assertEqual((report['delivered'], calls), ([], []))              # not idempotent: left for reconciliation
        self.assertEqual(self.journal.delivery_state(message)['delivery'], 'uncertain')


if __name__ == '__main__':
    unittest.main()
