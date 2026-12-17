/** Real Chromium + real server. Run from applications/chronos after npm run build.
 *  Playwright is a CI-only tool; it is not a Chronos runtime dependency. */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium } from 'playwright';

const output = resolve(process.env.CHRONOS_E2E_OUTPUT ?? '.e2e-artifacts');
await mkdir(output, { recursive: true });
const server = spawn('python', ['-u', '-m', 'applications.chronos.tests.serve_e2e', '--data-dir', resolve(output, 'data')],
  { cwd: resolve('../..'), env: process.env, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
let serverLog = '';
server.stdout.on('data', (data) => { serverLog += data.toString(); });
server.stderr.on('data', (data) => { serverLog += data.toString(); });
let browser;
const failures = [], verified = [];
try {
  await new Promise((resolveReady, reject) => {
    const timer = setTimeout(() => reject(new Error(`Server did not start: ${serverLog}`)), 15000);
    server.stdout.on('data', () => { if (serverLog.includes('CHRONOS_E2E_READY')) { clearTimeout(timer); resolveReady(); } });
    server.on('exit', (code) => { clearTimeout(timer); reject(new Error(`Server exited ${code}: ${serverLog}`)); });
  });
  browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  page.on('pageerror', (error) => failures.push(String(error)));
  await page.goto('http://127.0.0.1:18793/?token=chronos-browser-test-fixture-20261207');
  await page.getByRole('button', { name: 'New game', exact: true }).first().waitFor();
  let first = true;
  for (const size of [9, 11, 13]) for (const slots of [3, 4, 5, 6]) for (const delays of [false, true]) {
    await page.getByRole('button', { name: 'New game', exact: true }).first().click();
    const dialog = page.getByRole('dialog', { name: 'New game', exact: true });
    await dialog.waitFor();
    if (first) {
      assert.equal(await dialog.getByLabel('Movement slots per turn').inputValue(), '5');
      assert.equal(await dialog.getByLabel('Enable tactical delays').isChecked(), false);
    }
    await dialog.getByLabel('Board', { exact: true }).selectOption(String(size));
    await dialog.getByLabel('Movement slots per turn').selectOption(String(slots));
    await dialog.getByLabel('Enable tactical delays').setChecked(delays);
    await dialog.getByRole('button', { name: 'Start', exact: true }).click();
    const formations = page.getByRole('combobox', { name: 'Opening formation' });
    await formations.waitFor();
    await page.getByText('Valid deployment: all nine pieces are on the home rank.', { exact: true }).waitFor();
    const options = await formations.locator('option').allTextContents();
    for (const label of ['Classic', 'Central Concentration', 'Distributed Defence', 'Flank Reinforcement', 'Strategos Protection', 'Custom']) assert.ok(options.includes(label));
    assert.equal(await page.locator('.board-wrap .piece.p1:visible').count(), 0, 'Opponent pieces are hidden before confirmation');
    if (first) {
      await page.locator('.board-wrap .piece[data-id="A1"]').click();
      await page.locator('.board-wrap .piece[data-id="A5"]').click();
      assert.ok((await page.locator('.board-wrap [data-tile="4"]').getAttribute('aria-label')).includes('Scout A1'));
      await page.getByLabel('Custom formation name').fill('Browser shield');
      await page.getByRole('button', { name: 'Save / update', exact: true }).click();
      await formations.locator('option[value="saved:Browser shield"]').waitFor({ state: 'attached' });
      await page.getByLabel('Custom formation name').fill('Renamed shield');
      await page.getByRole('button', { name: 'Rename and save', exact: true }).click();
      await formations.locator('option[value="saved:Renamed shield"]').waitFor({ state: 'attached' });
      await page.getByRole('button', { name: 'Reset to Classic', exact: true }).click();
      assert.ok((await page.locator('.board-wrap [data-tile="0"]').getAttribute('aria-label')).includes('Scout A1'));
      await formations.selectOption('saved:Renamed shield');
      assert.ok((await page.locator('.board-wrap [data-tile="4"]').getAttribute('aria-label')).includes('Scout A1'));
      await page.screenshot({ path: resolve(output, 'custom-deployment.png'), fullPage: true });
      await page.getByRole('button', { name: 'Reset to Classic', exact: true }).click();
    } else {
      await formations.selectOption(['classic', 'central_concentration', 'distributed_defence', 'flank_reinforcement', 'strategos_protection'][verified.length % 5]);
      // Reset before the move interaction so A1 has the same relative home slot on every board.
      await page.getByRole('button', { name: 'Reset to Classic', exact: true }).click();
    }
    await page.getByRole('button', { name: 'Confirm deployment', exact: true }).click();
    const confirmation = page.getByRole('dialog', { name: 'Confirm this deployment?', exact: true });
    await confirmation.getByRole('button', { name: 'Confirm deployment', exact: true }).click();
    await page.getByRole('button', { name: 'Lock in plan', exact: true }).waitFor();
    assert.equal(await page.locator('.board-wrap .piece:visible').count(), 18);
    const offset = (size-9)/2;
    const origin = page.locator(`.board-wrap [data-tile="${offset}"]`);
    const destination = page.locator(`.board-wrap [data-tile="${size+offset}"]`);
    if (first) {
      await origin.focus();
      await origin.press('Enter');
      await origin.press('ArrowUp');
      await page.keyboard.press('Enter');
    } else {
      await page.locator('.board-wrap .piece[data-id="A1"]').click();
      await destination.click();
    }
    assert.equal(await page.locator('.timeline .slot').count(), slots);
    if (delays) {
      await page.getByRole('button', { name: '⏳ Insert Delay', exact: true }).click();
      assert.ok((await page.locator('.timeline').innerText()).includes('Delay'));
      await page.getByRole('button', { name: 'Move delay later', exact: true }).click();
      await page.getByText('A delay must precede a movement order.', { exact: true }).waitFor();
      assert.equal(await page.getByRole('button', { name: 'Lock in plan', exact: true }).isEnabled(), false);
      await page.getByRole('button', { name: 'Move delay earlier', exact: true }).click();
      if (slots === 6 && size === 13) {
        await page.setViewportSize({ width: 1024, height: 900 });
        await page.screenshot({ path: resolve(output, 'six-slot-delay-timeline.png'), fullPage: true });
        await page.setViewportSize({ width: 1440, height: 1000 });
      }
    } else assert.equal(await page.getByRole('button', { name: '⏳ Insert Delay', exact: true }).count(), 0);
    await page.getByRole('button', { name: 'Lock in plan', exact: true }).click();
    await page.getByText('Last turn played: 1', { exact: true }).waitFor();
    if (delays) assert.ok((await page.getByRole('log', { name: 'Game log' }).innerText()).includes('Player 1 delays for this slot'));
    verified.push({ size, slots, delays, result: 'passed' });
    first = false;
  }
  assert.deepEqual(failures, [], 'No browser runtime errors');
  await writeFile(resolve(output, 'results.json'), JSON.stringify({ verified, browserErrors: failures }, null, 2));
  console.log(`Verified ${verified.length} complete configuration flows in Chromium.`);
} catch (error) {
  await writeFile(resolve(output, 'failure.txt'), String(error.stack ?? error));
  if (browser) { const pages = browser.contexts().flatMap((context) => context.pages()); if (pages[0]) await pages[0].screenshot({ path: resolve(output, 'failure.png'), fullPage: true }); }
  throw error;
} finally {
  if (browser) await browser.close();
  server.kill('SIGTERM');
  await writeFile(resolve(output, 'server.log'), serverLog);
}
