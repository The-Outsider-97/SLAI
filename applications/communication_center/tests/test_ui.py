"""The built web client in a real browser against the real backend.

Skipped unless Playwright with Chromium is installed and the client is built
(``python -m applications.communication_center --build``).
Set SLAI_CC_SCREENSHOTS=<directory> to keep screenshots.
"""
import os
import threading
import unittest
from pathlib import Path

try:
    from playwright.sync_api import expect, sync_playwright
    from src.utils import sldc
    from applications.communication_center import app as center_app
    from applications.communication_center.tests import test_app
except ImportError as error:
    raise unittest.SkipTest(f'Browser test dependencies unavailable: {error}')

DIST = center_app.HERE / 'dist'


@unittest.skipUnless((DIST / 'index.html').is_file(), 'web client not built')
class BrowserTests(test_app.CenterCase):
    def start(self):
        server = center_app.build_server(center_app.CommunicationCenter(self.journal), test_app.TOKEN, client_dir=DIST)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def setUp(self):
        super().setUp()
        playwright = sync_playwright().start()
        self.addCleanup(playwright.stop)
        try:
            self.chromium = playwright.chromium.launch()
        except Exception as error:  # the browser binary is not installed
            self.skipTest(f'Chromium unavailable: {error}')
        self.addCleanup(self.chromium.close)
        self.problems = []

    def page(self, user=None, password=test_app.PASSWORD):
        context = self.chromium.new_context(accept_downloads=True, viewport={'width': 1280, 'height': 900})
        self.addCleanup(context.close)
        page = context.new_page()
        page.on('pageerror', lambda error: self.problems.append(str(error)))
        page.on('console', lambda message: self.problems.append(message.text)
                if 'Content Security Policy' in message.text else None)
        page.set_default_timeout(30_000)
        page.goto(f'http://127.0.0.1:{self.server.port}/?token={test_app.TOKEN}')
        if user:
            self.sign_in(page, user, password)
        return page

    def sign_in(self, page, user, password=test_app.PASSWORD):
        page.get_by_label('User name').fill(user)
        page.get_by_label('Passphrase', exact=True).fill(password)
        page.get_by_role('button', name='Sign in').click()

    def shot(self, page, name):
        directory = os.getenv('SLAI_CC_SCREENSHOTS')
        if directory:
            page.screenshot(path=str(Path(directory) / f'{name}.png'), full_page=True)

    def test_reading_filtering_graph_sessions_export_audit_and_sign_out(self):
        page = self.page()
        self.sign_in(page, 'analyst', 'wrong-passphrase-000')
        expect(page.locator('.notice.err')).to_contain_text('not accepted')
        self.shot(page, '1-sign-in')
        self.sign_in(page, 'analyst')
        expect(page.get_by_test_id('record')).to_have_count(3)
        self.assertNotIn('slai_cc_session', page.evaluate('document.cookie'))
        self.shot(page, '2-timeline')
        page.get_by_test_id('record').first.get_by_role('button').click()
        expect(page.get_by_test_id('detail')).to_contain_text('verified')
        expect(page.locator('.payload')).to_contain_text('fixture-secret-gamma')
        self.shot(page, '3-detail')
        page.get_by_role('button', name='Close', exact=True).last.click()

        page.get_by_label('Session').fill('s1')
        page.get_by_role('button', name='Search').click()
        expect(page.get_by_test_id('record')).to_have_count(2)

        page.get_by_role('tab', name='Agent graph').click()
        expect(page.get_by_test_id('graph')).to_be_visible()
        expect(page.locator('.agent-graph .node')).to_have_count(2)
        self.shot(page, '4-graph')
        page.get_by_role('tab', name='Sessions').click()
        page.get_by_role('button', name='Load whole session').click()
        expect(page.get_by_test_id('session-detail')).to_contain_text('Task t1')
        expect(page.get_by_test_id('session-detail')).to_contain_text('Every record of this session')
        self.shot(page, '5-session')

        page.get_by_test_id('export').click()
        page.get_by_label('Export passphrase').fill(test_app.EXPORT_PASSWORD)
        page.get_by_label('Repeat passphrase').fill(test_app.EXPORT_PASSWORD)
        with page.expect_download() as download:
            page.get_by_role('dialog').get_by_role('button', name='Export', exact=True).click()
        data = Path(download.value.path()).read_bytes()
        package = sldc.loads_package(data, password=test_app.EXPORT_PASSWORD)
        self.assertEqual(len(package.document['extensions']), 1)

        page.reload()   # the session survives a reload of the same tab
        expect(page.get_by_test_id('who')).to_contain_text('analyst')
        page.get_by_role('tab', name='Audit').click()
        expect(page.get_by_test_id('audit-event').first).to_be_visible()
        expect(page.locator('.panel')).to_contain_text('export')
        self.shot(page, '6-audit')
        expect(page.get_by_role('tab', name='Administration')).to_have_count(0)
        page.get_by_role('button', name='Sign out').click()
        expect(page.get_by_role('button', name='Sign in')).to_be_visible()
        page.reload()
        expect(page.get_by_role('button', name='Sign in')).to_be_visible()
        self.assertEqual(self.problems, [])

    def test_two_administrators_create_an_account_and_manage_keys(self):
        alice = self.page('alice')
        expect(alice.get_by_test_id('admin')).to_contain_text('Accounts')
        expect(alice.get_by_role('tab', name='Timeline')).to_have_count(0)
        alice.get_by_role('button', name='Add account…').click()
        alice.get_by_label('User name').fill('newcomer')
        for field in ('agents', 'sessions', 'kinds', 'classifications'):
            alice.get_by_label(f'Scope: {field}').fill('*')
        alice.get_by_role('button', name='Request approval').click()
        expect(alice.get_by_test_id('approval')).to_have_count(1)

        bob = self.page('bob')
        bob.get_by_test_id('approval').get_by_role('button', name='Approve').click()
        bob.get_by_role('dialog').get_by_role('button', name='Approve').click()
        expect(bob.get_by_test_id('approval')).to_contain_text('approved by bob')

        alice.reload()
        alice.get_by_test_id('approval').get_by_role('button', name='Execute').click()
        alice.get_by_label('Temporary passphrase for the account').fill(test_app.PASSWORD)
        alice.get_by_role('dialog').get_by_role('button', name='Execute').click()
        expect(alice.get_by_test_id('approval')).to_have_count(0)
        expect(alice.get_by_test_id('account').filter(has_text='newcomer')).to_contain_text('must change')

        alice.get_by_role('button', name='Verify integrity').click()
        expect(alice.get_by_test_id('verify-result')).to_contain_text('Verified 3 records')
        expect(alice.get_by_test_id('epoch')).to_have_count(1)
        alice.get_by_role('button', name='Rotate keys').click()
        alice.get_by_role('dialog').get_by_role('button', name='Proceed').click()
        expect(alice.get_by_test_id('epoch')).to_have_count(2)
        alice.get_by_role('button', name='Place hold…').click()
        alice.get_by_label('Applies to').select_option('session')
        alice.get_by_label('Value').fill('s1')
        alice.get_by_label('Reason').fill('case-7')
        alice.get_by_role('button', name='Place hold', exact=True).click()
        expect(alice.get_by_test_id('hold')).to_contain_text('case-7')
        self.shot(alice, '7-administration')

        newcomer = self.page('newcomer')
        expect(newcomer.get_by_role('heading', name='Change your passphrase')).to_be_visible()
        newcomer.get_by_label('Current passphrase').fill(test_app.PASSWORD)
        newcomer.get_by_label('New passphrase', exact=True).fill(test_app.NEW_PASSWORD)
        newcomer.get_by_label('Repeat new passphrase').fill(test_app.NEW_PASSWORD)
        newcomer.get_by_role('button', name='Change passphrase').click()
        self.sign_in(newcomer, 'newcomer', test_app.NEW_PASSWORD)
        expect(newcomer.get_by_test_id('record')).to_have_count(3)

        self.journal.revoke_user('newcomer')   # revocation reaches the open page at its next request
        newcomer.get_by_role('button', name='Search').click()
        expect(newcomer.get_by_text('Your session has ended')).to_be_visible()
        self.assertEqual(self.problems, [])


if __name__ == '__main__':
    unittest.main()
