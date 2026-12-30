"""The Communication Center over real HTTP against a real protected journal (no stubs)."""
import contextlib
import http.client
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

try:
    from src.communication.communication_storage import CommunicationJournal
    from src.communication.communication_types import new_message
    from src.utils import sldc
    from applications.communication_center import app as center_app
except ImportError as error:  # a minimal environment without the communication or application stack
    raise unittest.SkipTest(f'Communication Center dependencies unavailable: {error}')

PASSWORD = 'fixture-reader-passphrase-01'
NEW_PASSWORD = 'fixture-changed-passphrase-02'
EXPORT_PASSWORD = 'fixture-export-passphrase-03'
TOKEN = 'fixture-launch-token'
ALL = dict(agents=['*'], sessions=['*'], kinds=['*'], classifications=['*'])
NONE = dict(agents=[], sessions=[], kinds=[], classifications=[])


class Browser:
    """Keeps cookies and the page proof the way the web client does."""

    def __init__(self, port):
        self.port, self.cookies, self.proof = port, {'slai_communication_center_token': TOKEN}, ''

    def call(self, method, path, body=None, *, marker=True, headers=None):
        send = {'Host': f'127.0.0.1:{self.port}'}
        if self.cookies:
            send['Cookie'] = '; '.join(f'{k}={v}' for k, v in self.cookies.items())
        if self.proof:
            send['X-SLAI-CC-Proof'] = self.proof
        if marker and method != 'GET':
            send['X-SLAI-Communication_center'] = '1'
        send.update(headers or {})
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=60)
        try:
            connection.request(method, path, None if body is None else json.dumps(body).encode(), send)
            response = connection.getresponse()
            raw = response.read()
            for name, value in response.getheaders():
                if name.lower() == 'set-cookie':
                    key, _, rest = value.partition('=')
                    cookie = rest.split(';')[0]
                    if cookie:
                        self.cookies[key] = cookie
                    else:
                        self.cookies.pop(key, None)
            return response.status, dict(response.getheaders()), raw
        finally:
            connection.close()

    def json(self, method, path, body=None, **kwargs):
        status, _, raw = self.call(method, path, body, **kwargs)
        return status, json.loads(raw)

    def ok(self, method, path, body=None):
        status, value = self.json(method, path, body)
        assert status == 200 and value['ok'], (status, value)
        return value['data']

    def login(self, user, password=PASSWORD):
        data = self.ok('POST', '/api/login', {'user': user, 'password': password})
        self.proof = data['proof']
        return data


class CenterCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.directory = self.base / 'service'
        self.pin = CommunicationJournal.initialize(self.directory)
        self.journal = CommunicationJournal(self.directory, self.pin, anchor_dir=self.base / 'anchors')
        self.journal.add_user('reader', PASSWORD, dict(ALL, sessions=['s1']))
        self.journal.add_user('analyst', PASSWORD, ALL, permissions=['read', 'export', 'audit.read'])
        for name in ('alice', 'bob'):
            self.journal.add_user(name, PASSWORD, NONE, permissions=[
                'accounts.manage', 'keys.manage', 'retention.manage', 'integrity.verify'])
        self.records = [new_message('planner', 'worker', 'task', {'note': 'fixture-secret-alpha'}, session_id='s1',
                                    task_id='t1'),
                        new_message('worker', 'planner', 'response', {'note': 'fixture-secret-beta'}, session_id='s1'),
                        new_message('planner', 'auditor', 'event', {'note': 'fixture-secret-gamma'}, session_id='s2',
                                    classification='restricted')]
        for record in self.records:
            self.journal.append(record)
        self.server = self.start()

    def start(self):
        client = self.base / 'client'
        client.mkdir(exist_ok=True)
        (client / 'index.html').write_text('<!doctype html><title>t</title>', encoding='utf-8')
        server = center_app.build_server(center_app.CommunicationCenter(self.journal), TOKEN, client_dir=client)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def browser(self, user=None):
        browser = Browser(self.server.port)
        if user:
            browser.login(user)
        return browser


class SessionTests(CenterCase):
    def test_launch_token_marker_and_origin_are_required(self):
        outsider = self.browser()
        outsider.cookies = {}
        self.assertEqual(outsider.call('GET', '/api/state')[0], 401)
        browser = self.browser()
        self.assertEqual(browser.ok('GET', '/api/state'), {'signed_in': False})
        login = {'user': 'reader', 'password': PASSWORD}
        self.assertEqual(browser.call('POST', '/api/login', login, marker=False)[0], 401)
        self.assertEqual(browser.call('POST', '/api/login', login, headers={'Origin': 'http://evil.example'})[0], 401)
        self.assertEqual(browser.call('GET', '/api/state', headers={'Host': 'evil.example'})[0], 401)

    def test_login_cookie_is_protected_and_failures_are_uniform(self):
        browser = self.browser()
        unknown = browser.json('POST', '/api/login', {'user': 'nobody', 'password': PASSWORD})
        wrong = browser.json('POST', '/api/login', {'user': 'reader', 'password': 'wrong-passphrase-000'})
        self.assertEqual(unknown, wrong)
        self.assertEqual(wrong[0], 401)
        status, headers, raw = browser.call('POST', '/api/login', {'user': 'reader', 'password': PASSWORD})
        self.assertEqual(status, 200)
        cookie = headers['Set-Cookie']
        for flag in ('HttpOnly', 'SameSite=Strict', 'Path=/api'):
            self.assertIn(flag, cookie)
        token = browser.cookies['slai_cc_session']
        self.assertNotIn(token.encode(), raw)
        self.assertNotIn(PASSWORD.encode(), raw)

    def test_neither_cookie_nor_proof_works_alone(self):
        browser = self.browser('reader')
        self.assertTrue(browser.ok('GET', '/api/state')['signed_in'])
        proof, browser.proof = browser.proof, ''
        status, value = browser.json('GET', '/api/records')
        self.assertEqual((status, value['error']['code']), (401, 'session_expired'))
        self.assertFalse(browser.ok('GET', '/api/state')['signed_in'])
        other = self.browser()
        other.proof = proof
        self.assertEqual(other.call('GET', '/api/records')[0], 401)

    def test_logout_revocation_and_restart_end_access(self):
        browser = self.browser('reader')
        stolen = dict(browser.cookies), browser.proof
        browser.ok('POST', '/api/logout')
        browser.cookies, browser.proof = stolen
        self.assertEqual(browser.call('GET', '/api/records')[0], 401)
        browser = self.browser('reader')
        self.journal.revoke_user('reader')
        status, value = browser.json('GET', '/api/records')
        self.assertEqual((status, value['error']['code']), (401, 'session_expired'))
        analyst = self.browser('analyst')
        restarted = Browser(self.start().port)
        restarted.cookies, restarted.proof = analyst.cookies, analyst.proof
        self.assertEqual(restarted.call('GET', '/api/records')[0], 401)


class RecordTests(CenterCase):
    def test_scope_filters_pagination_and_integrity_metadata(self):
        reader = self.browser('reader')
        page = reader.ok('GET', '/api/records?limit=1')
        self.assertEqual(len(page['records']), 1)
        rest = reader.ok('GET', f"/api/records?limit=5&after={page['next_cursor']}")
        seen = [r['id'] for r in page['records'] + rest['records']]
        self.assertEqual(seen, [r['id'] for r in self.records[:2]])
        self.assertEqual(page['metadata'][seen[0]]['integrity'], 'verified')
        self.assertNotIn('scope_filtered', page)
        status, value = reader.json('GET', '/api/records?session=s2')
        self.assertEqual((status, value['error']['code']), (403, 'forbidden'))
        self.assertEqual(reader.call('GET', '/api/records?kind=nonsense')[0], 400)
        self.assertEqual(reader.call('GET', '/api/audit')[0], 403)
        self.assertEqual(reader.call('GET', '/api/admin/overview')[0], 403)
        self.assertEqual(reader.call('POST', '/api/export', {'passphrase': EXPORT_PASSWORD})[0], 403)

    def test_export_is_encrypted_and_matches_filters(self):
        analyst = self.browser('analyst')
        status, headers, data = analyst.call('POST', '/api/export', {
            'passphrase': EXPORT_PASSWORD, 'filters': {'session': 's1'}})
        self.assertEqual(status, 200, data)
        self.assertEqual(headers['X-SLAI-Records'], '2')
        self.assertIn('.sldc', headers['Content-Disposition'])
        self.assertNotIn(b'fixture-secret-alpha', data)
        package = sldc.loads_package(data, password=EXPORT_PASSWORD)
        self.assertIn('fixture-secret-alpha', json.dumps(package.document))
        self.assertNotIn('fixture-secret-gamma', json.dumps(package.document))
        events = analyst.ok('GET', '/api/audit?limit=20')['events']
        self.assertTrue(any(e['action'] == 'export' and e['status'] == 'allowed' for e in events))

    def test_tampered_record_is_reported_not_returned(self):
        analyst = self.browser('analyst')
        path = next(self.directory.glob(f"journal/*/{self.records[0]['id']}.sldc"))
        path.write_bytes(path.read_bytes()[:-3] + b'xyz')
        status, _, raw = analyst.call('GET', '/api/records')
        self.assertEqual(status, 500, raw)
        self.assertEqual(json.loads(raw)['error']['code'], 'integrity_failure')
        self.assertNotIn(b'fixture-secret', raw)


class AdministrationTests(CenterCase):
    def test_two_person_account_creation_and_forced_passphrase_change(self):
        alice, bob = self.browser('alice'), self.browser('bob')
        parameters = {'user': 'newcomer', 'scope': ALL, 'permissions': ['read']}
        self.assertEqual(alice.call('POST', '/api/admin/request', {
            'action': 'add_user', 'parameters': dict(parameters, password=NEW_PASSWORD)})[0], 400)
        approval = alice.ok('POST', '/api/admin/request', {'action': 'add_user', 'parameters': parameters})
        approval = approval['approval_id']
        execute = {'action': 'add_user', 'parameters': dict(parameters, password=PASSWORD), 'approval_id': approval}
        self.assertEqual(alice.call('POST', '/api/admin/perform', execute)[0], 403)   # not yet approved
        self.assertEqual(alice.call('POST', '/api/admin/approve', {'approval_id': approval})[0], 403)
        bob.ok('POST', '/api/admin/approve', {'approval_id': approval})
        widened = dict(execute, parameters=dict(execute['parameters'], permissions=['read', 'export']))
        self.assertEqual(alice.call('POST', '/api/admin/perform', widened)[0], 403)
        alice.ok('POST', '/api/admin/perform', execute)
        self.assertIn('newcomer', bob.ok('GET', '/api/admin/overview')['accounts'])

        newcomer = self.browser()
        self.assertTrue(newcomer.login('newcomer')['must_change'])
        self.assertEqual(newcomer.call('GET', '/api/records')[0], 403)
        newcomer.ok('POST', '/api/password', {'user': 'newcomer', 'password': PASSWORD, 'new_password': NEW_PASSWORD})
        newcomer.proof = ''
        self.assertFalse(newcomer.login('newcomer', NEW_PASSWORD)['must_change'])
        self.assertEqual(len(newcomer.ok('GET', '/api/records')['records']), 3)

    def test_direct_actions_preview_verify_and_parameter_limits(self):
        alice = self.browser('alice')
        before = alice.ok('GET', '/api/admin/overview')['current_epoch']
        alice.ok('POST', '/api/admin/perform', {'action': 'rotate_keys', 'parameters': {}})
        self.assertNotEqual(alice.ok('GET', '/api/admin/overview')['current_epoch'], before)
        preview = alice.ok('POST', '/api/admin/perform', {
            'action': 'erase', 'parameters': {'record_ids': [self.records[0]['id']], 'reason': 'ticket-1'},
            'apply': False})['result']
        self.assertEqual(preview['candidates'], [self.records[0]['id']])
        # applying without a second administrator is refused, and so is moving the retention clock
        self.assertEqual(alice.call('POST', '/api/admin/perform', {'action': 'purge', 'parameters': {}})[0], 403)
        for parameters in ({'now': '2099-01-01T00:00:00+00:00'}, {'actor': 'bob'}):
            self.assertEqual(alice.call('POST', '/api/admin/perform', {
                'action': 'purge', 'parameters': parameters, 'apply': False})[0], 400)
        self.assertEqual(alice.call('POST', '/api/admin/perform', {
            'action': 'revoke_user', 'parameters': {'user': 'alice'}})[0], 403)
        self.assertTrue(alice.ok('POST', '/api/admin/verify')['ok'])
        self.assertEqual(alice.call('GET', '/api/records')[0], 403)   # administrators do not read content
        self.assertEqual(self.browser('reader').call('POST', '/api/admin/perform', {
            'action': 'rotate_keys', 'parameters': {}})[0], 403)


class StartupTests(unittest.TestCase):
    def test_remote_hosts_and_missing_configuration_are_refused(self):
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(center_app.main(['--host', '0.0.0.0']), 2)
            with tempfile.TemporaryDirectory() as empty:
                (Path(empty) / 'index.html').write_text('x', encoding='utf-8')
                self.assertEqual(center_app.main(['--client-dir', empty, '--service-dir', '', '--trusted-root', '']), 2)
                self.assertEqual(center_app.main(['--client-dir', empty, '--service-dir', str(Path(empty) / 'none'),
                                                  '--trusted-root', 'a' * 64, '--no-browser']), 1)

    def test_settings_that_cannot_be_read_stop_the_start_and_are_never_taken_for_off(self):
        from src.communication import communication_host as host
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'index.html').write_text('x', encoding='utf-8')
            broken = Path(folder, 'broken.yaml')
            broken.write_text('communication: [', encoding='utf-8')
            arguments = ['--client-dir', folder, '--service-dir', str(Path(folder, 'none')), '--trusted-root', 'a' * 64, '--no-browser']
            cases = {'missing file': (mock.patch.object(host, 'GLOBAL_CONFIG', Path(folder, 'none.yaml')), 'none.yaml cannot be read'),
                     'broken file': (mock.patch.object(host, 'GLOBAL_CONFIG', broken), 'broken.yaml cannot be read'),
                     'missing library': (mock.patch.dict(sys.modules, {'yaml': None}), 'PyYAML is not installed')}
            for name, (fault, reason) in cases.items():
                with self.subTest(name), fault:
                    with self.assertRaises(host.CommunicationStartupError):
                        host.settings_from_config()
                    said = io.StringIO()
                    with contextlib.redirect_stderr(said), contextlib.redirect_stdout(io.StringIO()):
                        self.assertEqual(center_app.main(arguments), 1)
                    self.assertIn(reason, said.getvalue())


if __name__ == '__main__':
    unittest.main()
