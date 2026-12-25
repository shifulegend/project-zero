// e2e_webui_no_model.js — the web UI on a server started without --model (issue #153): "No model
// loaded", Send disabled, "Use" on a downloaded model's row, loading, then a chat reply.
//
// Usage: make release CC=gcc, then, with Playwright installed:
//   NODE_PATH=$(npm root -g) PZ_E2E_MODEL=path/to/SmolLM2-135M-Instruct-Q8_0.gguf \
//       node tests/e2e_webui_no_model.js [screenshot-dir]
// Not part of `make test` (needs a browser and a model). The model is copied into a scratch models
// folder under the catalogue's name for it, so nothing is downloaded.
const { chromium } = require('playwright');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');

const BIN = process.env.PZ_BIN || './pz';
const MODEL = process.env.PZ_E2E_MODEL || 'models/SmolLM2-135M-Instruct-Q8_0.gguf';
const PORT = Number(process.env.PZ_PORT || 18541);
const base = `http://127.0.0.1:${PORT}`;
const shots = process.argv[2];

let failures = 0;
function check(label, ok) {
    console.log(`  [${ok ? 'PASS' : 'FAIL'}] ${label}`);
    if (!ok) failures++;
}

async function waitUp() {
    for (let i = 0; i < 200; i++) {
        try {
            if ((await fetch(`${base}/health`)).ok) return;
        } catch {
            /* not listening yet */
        }
        await new Promise((r) => setTimeout(r, 100));
    }
    throw new Error('server did not start');
}

(async () => {
    const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'pz-nomodel-'));
    const repo = path.join(scratch, 'data/project-zero/models/bartowski/SmolLM2-135M-Instruct-GGUF');
    fs.mkdirSync(repo, { recursive: true });
    fs.copyFileSync(MODEL, path.join(repo, 'SmolLM2-135M-Instruct-Q8_0.gguf'));
    const env = { ...process.env, HOME: scratch, XDG_DATA_HOME: path.join(scratch, 'data') };
    delete env.PZ_MODEL;
    env.XDG_CONFIG_HOME = path.join(scratch, 'config');
    const server = spawn(BIN, ['--server', '--port', String(PORT), '--no-calibrate'], {
        env,
        stdio: 'ignore',
    });
    let browser;
    try {
        await waitUp();
        browser = await chromium.launch();
        const page = await browser.newPage({ viewport: { width: 1100, height: 750 }, deviceScaleFactor: 2 });
        const errors = [];
        page.on('pageerror', (e) => errors.push(String(e)));
        await page.goto(base);
        await page.getByText('No model loaded. Pick one to start chatting.').waitFor();
        check('says no model is loaded', true);
        const box = page.getByRole('textbox', { name: /^Message/ });
        await box.fill('What is the capital of France?');
        const send = page.getByRole('button', { name: 'Send' });
        check('Send is disabled', await send.isDisabled());
        if (shots) await page.screenshot({ path: path.join(shots, 'no-model.png') });

        await page.getByRole('button', { name: 'Choose a model' }).click();
        const use = page.getByRole('button', { name: 'Use SmolLM2 135M Instruct Q8_0' });
        await use.waitFor();
        check('the downloaded file offers Use', (await use.textContent()).trim() === 'Use');
        if (shots) await page.screenshot({ path: path.join(shots, 'use-model.png') });
        await use.click();
        await page.getByText('Ask project-zero anything.').waitFor({ timeout: 60000 });
        check('the chat is ready', true);
        check(
            'the model strip names the file',
            await page.getByText('SmolLM2-135M-Instruct-Q8_0.gguf').first().isVisible()
        );
        await box.fill('What is the capital of France?');
        await send.click();
        await page.getByRole('log').getByText(/Paris/).waitFor({ timeout: 60000 });
        check('it answers', true);
        if (shots) await page.screenshot({ path: path.join(shots, 'loaded.png') });
        check(`no page errors ${errors.join('; ')}`, errors.length === 0);
    } catch (e) {
        check(String(e), false);
    } finally {
        if (browser) await browser.close();
        server.kill('SIGINT');
        fs.rmSync(scratch, { recursive: true, force: true });
    }
    console.log(failures ? `e2e_webui_no_model: ${failures} check(s) failed` : 'e2e_webui_no_model: OK');
    process.exit(failures ? 1 : 0);
})();
