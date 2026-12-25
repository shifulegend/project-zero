// e2e_webui_models.js — the web UI's Models panel against a live `pz --server` and a fake model
// hub (issue #150, section 3.6): open Models from the model strip, download the recommended file
// with the row's one button (progress -> Copy run command, the same button element throughout),
// pick another file in Details and stop it (the partial file stays, Resume is offered), tab stops
// at rest, keyboard Tab/Esc, no horizontal scroll at 375 px, and Settings and Chat still work.
//
// The hub is a loopback http:// server started here (PZ_HF_ENDPOINT accepts https, a loopback http
// and file://): unlike file:// it can be slow, so a progress bar and a cancel have something to
// act on. It serves the tree listing, ranged file downloads and LFS checksums like the real hub.
//
// Usage: make release CC=gcc, then, with Playwright installed:
//   NODE_PATH=$(npm root -g) node tests/e2e_webui_models.js
// Environment: PZ_BIN (default ./pz), PZ_MODEL (default models/smollm2-q8_0.gguf), PZ_PORT.
// Not part of `make test` (needs a browser and a model).
const { chromium } = require('playwright');
const http = require('http');
const crypto = require('crypto');
const fs = require('fs');
const os = require('os');
const path = require('path');
const { spawn } = require('child_process');

const BIN = process.env.PZ_BIN || './pz';
const MODEL = process.env.PZ_MODEL || 'models/smollm2-q8_0.gguf';
const PORT = Number(process.env.PZ_PORT || 18431);
const HUB_PORT = PORT + 1;
const base = `http://127.0.0.1:${PORT}`;

// name -> file and pace: Q4_K_M takes about 2 s; Q8_0 (at most 25% bigger, so Q4_K_M stays the
// recommended file) takes about 18 s, long enough to cancel.
const FILES = {
    'tiny-Q4_K_M.gguf': { buf: Buffer.alloc(3000000, 7), chunk: 65536, delay: 40 },
    'tiny-Q8_0.gguf': { buf: Buffer.alloc(3600000, 9), chunk: 8192, delay: 40 },
};
for (const f of Object.values(FILES)) f.sha = crypto.createHash('sha256').update(f.buf).digest('hex');

function treeJson() {
    return JSON.stringify(
        Object.entries(FILES).map(([name, f]) => ({
            type: 'file',
            path: name,
            size: f.buf.length,
            lfs: { oid: f.sha, size: f.buf.length },
        })),
    );
}

function serveFile(req, res, f) {
    const m = /bytes=(\d+)-/.exec(req.headers.range || '');
    const start = m ? Number(m[1]) : 0;
    res.writeHead(m ? 206 : 200, {
        'Content-Length': f.buf.length - start,
        'Content-Range': `bytes ${start}-${f.buf.length - 1}/${f.buf.length}`,
    });
    let at = start;
    const tick = () => {
        if (res.destroyed || at >= f.buf.length) return res.end();
        res.write(f.buf.subarray(at, Math.min(at + f.chunk, f.buf.length)));
        at += f.chunk;
        setTimeout(tick, f.delay);
    };
    tick();
}

function startHub() {
    const server = http.createServer((req, res) => {
        const url = req.url.split('?')[0];
        if (url === '/api/models/acme/tiny-GGUF/tree/main') {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            return res.end(treeJson());
        }
        const m = /^\/acme\/tiny-GGUF\/resolve\/main\/(.+)$/.exec(url);
        if (m && FILES[m[1]]) return serveFile(req, res, FILES[m[1]]);
        res.writeHead(404);
        res.end();
    });
    return new Promise((resolve) => server.listen(HUB_PORT, '127.0.0.1', () => resolve(server)));
}

function manifest() {
    const v = (quant, name, rec) => ({
        quant,
        file: name,
        bytes: FILES[name].buf.length,
        sha256: FILES[name].sha,
        ...(rec ? { recommended: true } : {}),
    });
    return JSON.stringify({
        schema: 1,
        catalog_version: 1,
        generated_at: '2026-12-25T00:00:00Z',
        expires_at: '2099-01-01T00:00:00Z',
        families: [
            {
                id: 'tiny',
                name: 'Tiny Family',
                vendor: 'Acme',
                blurb: 'A fake family for the e2e test.',
                arch: 'llama',
                models: [
                    {
                        id: 'tiny-1b',
                        name: 'Tiny 1B',
                        params: 1000000000,
                        tags: ['chat'],
                        license: { spdx: 'mit', url: 'https://example.org/mit' },
                        support: 'tested',
                        source: { repo: 'acme/tiny-GGUF' },
                        variants: [
                            v('Q4_K_M', 'tiny-Q4_K_M.gguf', true),
                            v('Q8_0', 'tiny-Q8_0.gguf', false),
                        ],
                    },
                ],
            },
        ],
    });
}

async function waitHealthy() {
    for (let i = 0; i < 100; i++) {
        try {
            if ((await fetch(base + '/health')).ok) return;
        } catch (e) {
            /* not up yet */
        }
        await new Promise((r) => setTimeout(r, 200));
    }
    throw new Error('server did not start');
}

(async () => {
    const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'pz-e2e-models-'));
    const hub = await startHub();
    fs.writeFileSync(path.join(scratch, 'catalog.json'), manifest());
    const env = {
        ...process.env,
        PZ_HF_ENDPOINT: `http://127.0.0.1:${HUB_PORT}`,
        PZ_CATALOG: path.join(scratch, 'catalog.json'),
        XDG_DATA_HOME: path.join(scratch, 'data'),
        PZ_CACHE_DIR: path.join(scratch, 'cache'),
    };
    const server = spawn(
        BIN,
        ['--server', '--port', String(PORT), '--model', MODEL, '--threads', '2', '--no-calibrate'],
        { env, stdio: 'ignore' },
    );
    let fails = 0;
    const ok = (c, m) => {
        console.log((c ? '[PASS] ' : '[FAIL] ') + m);
        if (!c) fails++;
    };
    const b = await chromium.launch();
    try {
        await waitHealthy();
        const p = await b.newPage({ viewport: { width: 1200, height: 800 } });
        const errs = [];
        p.on('pageerror', (e) => errs.push(String(e)));
        await p.goto(base);
        await p.waitForSelector('textarea');

        // A) open from the model strip, download the recommended file with the row's button
        const modelsBtn = p.getByRole('button', { name: /^Models/ });
        ok((await modelsBtn.count()) === 1, 'A: one Models button (features.catalog)');
        ok(await modelsBtn.evaluate((e) => !!e.closest('.model-info')), 'A: it sits on the model strip');
        await modelsBtn.click();
        const dialog = p.getByRole('dialog');
        await dialog.getByRole('heading', { name: 'Models' }).waitFor();
        await dialog.getByRole('heading', { name: /Tiny Family/ }).waitFor();
        ok(true, 'A: the drawer opens with the family as a heading');
        ok((await dialog.getByText(/^This computer: /).count()) === 1, 'A: one line about this computer');
        const line = await dialog.locator('.line2').first().textContent();
        ok(/Memory: (fits|tight|too large)/.test(line) && /MB/.test(line), 'A: line 2 has size and fit: ' + line.trim());
        const stops = await dialog.evaluate((d) =>
            [...d.querySelectorAll('button, input, a[href], summary')].filter((e) => e.offsetParent && e.tabIndex >= 0).length,
        );
        ok(stops === 3 + 2 * 1, 'A: tab stops at rest are Close, search, Downloaded and 2 per row: ' + stops);
        const slot = dialog.getByRole('button', { name: /^Download Tiny 1B, / });
        const el = await slot.elementHandle();
        await slot.click();
        const bar = dialog.locator('progress').first();
        await bar.waitFor({ timeout: 5000 });
        ok(true, 'A: a progress bar appears in the row');
        const sawText = await p
            .waitForFunction(() => /\d+%, .* of /.test(document.querySelector('[role=dialog] progress')?.getAttribute('aria-valuetext') || ''), null, { timeout: 8000 })
            .then(() => true, () => false);
        ok(sawText, 'A: the bar has aria-valuetext like "42%, 1.2 MB of 3.0 MB"');
        await dialog.getByRole('button', { name: /^Copy the command that runs Tiny 1B/ }).waitFor({ timeout: 20000 });
        ok(await el.evaluate((e) => e.isConnected && e.textContent.trim() === 'Copy run command'), 'A: the same button now reads Copy run command');
        ok((await dialog.getByText(/Run: pz run acme\/tiny-GGUF:Q4_K_M --server/).count()) === 1, 'A: line 2 gives the run command');
        const said = await p.locator('[role=status][aria-live=polite]').first().textContent();
        ok(/is ready/.test(said), 'A: the live region announced completion: ' + said);

        // B) another file from Details, stopped: the partial file stays and Resume is offered
        await dialog.getByRole('button', { name: /Tiny 1B$/ }).click();
        ok((await dialog.getByRole('link', { name: 'mit' }).getAttribute('rel')) === 'noopener noreferrer', 'B: licence link has rel');
        await dialog.getByRole('radio', { name: /^Q8_0/ }).check();
        await dialog.getByRole('button', { name: /^Download Tiny 1B Q8_0, / }).click();
        await dialog.getByRole('button', { name: 'Stop download of Tiny 1B' }).waitFor({ timeout: 5000 });
        await p.waitForFunction(() => /\d+%/.test(document.querySelector('[role=dialog] progress')?.getAttribute('aria-valuetext') || ''), null, { timeout: 8000 });
        await dialog.getByRole('button', { name: 'Stop download of Tiny 1B' }).click();
        await dialog.getByText(/^Stopped\. .* kept\.$/).waitFor({ timeout: 5000 });
        ok(true, 'B: Stop ends the download and says what was kept');
        await dialog.getByRole('button', { name: /^Resume Tiny 1B/ }).waitFor();
        ok(true, 'B: Resume is offered');
        const dir = path.join(scratch, 'data', 'project-zero', 'models', 'acme', 'tiny-GGUF');
        const parts = fs.existsSync(dir) ? fs.readdirSync(dir).filter((n) => n.endsWith('.part')) : [];
        ok(parts.length === 1 && fs.statSync(path.join(dir, parts[0])).size > 0, 'B: the .part file stays: ' + parts);

        // C) keyboard: Tab stays inside the dialog, Esc closes and returns focus
        let inside = true;
        for (let i = 0; i < 60; i++) {
            await p.keyboard.press('Tab');
            inside = inside && (await p.evaluate(() => !!document.activeElement?.closest('[role=dialog]')));
        }
        ok(inside, 'C: 60 Tab presses never leave the dialog');
        await p.keyboard.press('Escape');
        await p.getByRole('dialog').waitFor({ state: 'detached' });
        ok(await p.evaluate(() => /^Models/.test(document.activeElement?.textContent || '')), 'C: Esc closes and focus returns to Models');

        // D) 375 px: nothing scrolls sideways
        await p.setViewportSize({ width: 375, height: 800 });
        await p.getByRole('button', { name: /^Models/ }).click();
        await p.getByRole('dialog').getByRole('button', { name: /Tiny 1B$/ }).click();
        const wide = await p.evaluate(() => {
            const d = document.querySelector('[role=dialog]');
            return [document.documentElement.scrollWidth - document.documentElement.clientWidth, d.scrollWidth - d.clientWidth];
        });
        ok(wide[0] <= 0 && wide[1] <= 0, 'D: no horizontal scroll at 375 px ' + JSON.stringify(wide));
        const small = await p.evaluate(() => [...document.querySelectorAll('[role=dialog] button')].filter((b) => b.offsetParent && b.getBoundingClientRect().height < 44).length);
        ok(small === 0, 'D: every visible button is at least 44px tall at 375 px (' + small + ' smaller)');
        await p.keyboard.press('Escape');
        await p.setViewportSize({ width: 1200, height: 800 });

        // E) Settings and Chat still work
        await p.getByRole('button', { name: /^Settings/ }).click();
        await p.getByRole('dialog').getByRole('heading', { name: 'Settings' }).waitFor();
        ok(true, 'E: Settings still opens');
        await p.keyboard.press('Escape');
        await p.fill('textarea', 'List three colors.');
        await p.keyboard.press('Enter');
        await p.waitForSelector('.stop-btn', { timeout: 5000 }).catch(() => {});
        await p.waitForSelector('.send-btn', { timeout: 60000 });
        ok((await p.locator('.bubble').count()) >= 2, 'E: a chat reply arrived');
        ok(errs.length === 0, 'no page errors ' + JSON.stringify(errs));
    } catch (e) {
        console.log('[FAIL] exception: ' + e.stack);
        fails++;
    } finally {
        await b.close();
        server.kill('SIGTERM');
        hub.close();
        fs.rmSync(scratch, { recursive: true, force: true });
    }
    console.log(fails ? `${fails} FAILED` : 'all passed');
    process.exit(fails ? 1 : 0);
})();
