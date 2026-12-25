// e2e_webui_stop.js — the web UI's Stop and New chat buttons work while a reply is generating:
// Stop 250 ms after Send ends the stream and the server counts a cancelled generation; New chat
// mid-stream cancels it and clears the conversation; a message sent afterwards completes.
//
// Usage: start a server with a real model and metrics, then run with Playwright installed:
//   ./pz --server --metrics --port 18392 --model models/<m>.gguf --threads 4 --no-calibrate &
//   NODE_PATH=$(npm root -g) node tests/e2e_webui_stop.js
// Not part of `make test` (needs a browser and a model that takes seconds to answer).
const { chromium } = require('playwright');
const base = 'http://127.0.0.1:18392';
(async () => {
    const b = await chromium.launch();
    let fails = 0;
    const ok = (c, m) => {
        console.log((c ? '[PASS] ' : '[FAIL] ') + m);
        if (!c) fails++;
    };
    async function fresh() {
        const p = await b.newPage();
        const errs = [];
        const posts = [];
        p.on('pageerror', (e) => errs.push(String(e)));
        p.on('request', (r) => {
            if (r.method() === 'POST') posts.push(r.url().replace(base, ''));
        });
        await p.goto(base);
        await p.waitForSelector('textarea');
        return { p, errs, posts };
    }
    const metric = async (n) =>
        Number(
            ((await (await fetch(base + '/metrics')).text()).match(
                new RegExp('^project_zero_' + n + '\\s+(\\d+)', 'm'),
            ) || [0, -1])[1],
        );
    // A) Stop 250 ms after Send, before any token
    let { p, errs, posts } = await fresh();
    await p.fill('textarea', 'Write a very long story about a dragon.');
    await p.keyboard.press('Enter');
    await p.waitForSelector('.stop-btn');
    await p.waitForTimeout(250);
    await p.click('.stop-btn');
    const gone = await p.waitForSelector('.stop-btn', { state: 'detached', timeout: 3000 }).then(
        () => true,
        () => false,
    );
    ok(gone, 'A: stop button goes away within 3 s of an early Stop');
    ok((await p.locator('.send-btn').count()) > 0, 'A: send button is back');
    ok(errs.length === 0, 'A: no page errors ' + JSON.stringify(errs));
    await p.waitForTimeout(2500);
    const tk = await metric('tokens_generated_total'),
        cc = await metric('generations_cancelled_total');
    console.log('metrics: tokens_generated_total', tk, 'cancelled', cc);
    ok(tk >= 0 && tk < 100, 'A: the server ended the generation early (tokens ' + tk + ')');
    ok(cc >= 1, 'A: the server counted a cancelled generation (' + cc + ')');
    // B) New chat mid-stream
    ({ p, errs, posts } = await fresh());
    await p.fill('textarea', 'Write a very long story about a dragon.');
    await p.keyboard.press('Enter');
    await p.waitForSelector('.stop-btn');
    await p.waitForTimeout(2500);
    ok((await p.locator('.bubble').count()) >= 2, 'B: bubbles exist before New chat');
    await p.click('text=New chat');
    const gone2 = await p.waitForSelector('.stop-btn', { state: 'detached', timeout: 3000 }).then(
        () => true,
        () => false,
    );
    ok(gone2, 'B: New chat mid-stream ends the stream');
    ok((await p.locator('.bubble').count()) === 0, 'B: conversation is cleared');
    ok(errs.length === 0, 'B: no page errors ' + JSON.stringify(errs));
    await p.waitForTimeout(500);
    // C) a normal reply still works afterwards
    await p.fill('textarea', 'Say hi');
    await p.keyboard.press('Enter');
    await p.waitForSelector('.stop-btn', { state: 'detached', timeout: 60000 });
    const txt = await p.locator('.messages').innerText();
    ok(
        txt.length > 10,
        'C: a new message after New chat completes: ' + JSON.stringify(txt.slice(0, 60)),
    );
    await b.close();
    process.exit(fails ? 1 : 0);
})();
