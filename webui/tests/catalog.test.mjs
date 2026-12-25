import test from 'node:test';
import assert from 'node:assert/strict';
import {
  formatBytes,
  formatParams,
  fitText,
  recommendedLine,
  recommendedVariant,
  otherVariants,
  supportText,
  filterFamilies,
  installedFiles,
  looksLikeRef,
  pullCommand,
  runCommand,
  shellWord,
  percent,
  progressText,
  newSpeed,
  updateSpeed,
  speedText,
  durationText,
  announce,
  failureText,
  phaseText,
  isActive,
  jobQuery,
} from '../.test-build/catalog.js';

const v = (quant, bytes, state, extra = {}) => ({
  quant,
  file: `m-${quant}.gguf`,
  ref: `acme/m-GGUF:${quant}`,
  bytes,
  min_ram_gb: null,
  fit: {
    state,
    need_bytes: Math.round(bytes * 1.125 + 268435456),
    free_bytes: 15e9,
    disk_ok: true,
  },
  installed: false,
  recommended: false,
  ...extra,
});
const model = (id, name, variants, extra = {}) => ({
  id,
  name,
  repo: `acme/${id}-GGUF`,
  params: 1.7e9,
  context_length: 4096,
  tags: ['chat'],
  license: { spdx: 'mit', url: null },
  gated: false,
  support: 'tested',
  recommended: null,
  variants,
  ...extra,
});
const families = [
  {
    id: 'alpha',
    name: 'Alpha',
    vendor: 'Acme Labs',
    blurb: 'Small.',
    arch: 'llama',
    models: [
      model('alpha-small', 'Alpha Small', [
        v('Q4_K_M', 4.9e9, 'fits', { recommended: true }),
        v('Q8_0', 8e9, 'tight'),
        v('Q2_K', 2e9, 'fits'),
      ]),
      model('alpha-big', 'Alpha Big', [v('Q4_K_M', 40e9, 'too large')], {
        params: 70e9,
        tags: ['code'],
      }),
    ],
  },
  {
    id: 'beta',
    name: 'Beta',
    vendor: 'Other Co',
    blurb: 'Ternary.',
    arch: 'bitnet',
    models: [
      model('beta-one', 'Beta One', [v('i2_s', 1e9, 'fits', { installed: true })], {
        params: 135e6,
      }),
    ],
  },
];

test('sizes use decimal units like the CLI', () => {
  assert.equal(formatBytes(4.9e9), '4.9 GB');
  assert.equal(formatBytes(145e6), '145 MB');
  assert.equal(formatBytes(512), '1 KB');
  assert.equal(formatBytes(-1), 'unknown');
  assert.equal(formatBytes(null), 'unknown');
  assert.equal(formatParams(1.7e9), '1.7B');
  assert.equal(formatParams(135e6), '135M');
  assert.equal(formatParams(0), '?');
});

test('fit is words and numbers', () => {
  assert.equal(fitText(families[0].models[0].variants[0]), 'fits (needs about 6 GB of 15 GB free)');
  assert.match(
    fitText(families[0].models[0].variants[1]),
    /^tight \(needs about 9 GB of 15 GB free\)$/
  );
  assert.match(
    fitText(families[0].models[1].variants[0]),
    /^too large \(needs about 45 GB, only 15 GB free\)$/
  );
  const unknown = v('Q4_K_M', 1e9, 'unknown');
  unknown.fit.free_bytes = null;
  assert.match(fitText(unknown), /free memory could not be read/);
});

test('the recommended line has quant, size and fit', () => {
  assert.equal(
    recommendedLine(families[0].models[0]),
    'Recommended for your RAM: Q4_K_M · 4.9 GB · fits (needs about 6 GB of 15 GB free)'
  );
  assert.equal(recommendedLine(model('x', 'X', [])), 'No files listed');
});

test('other quants exclude the pick and are smallest first', () => {
  const m = families[0].models[0];
  assert.equal(recommendedVariant(m).quant, 'Q4_K_M');
  assert.deepEqual(
    otherVariants(m).map((x) => x.quant),
    ['Q2_K', 'Q8_0']
  );
  assert.equal(recommendedVariant(model('y', 'Y', [v('Q8_0', 1, 'fits')])).quant, 'Q8_0');
});

test('support is text', () => {
  assert.equal(supportText('tested'), 'Tested with pz');
  assert.equal(supportText('expected'), 'Expected to work');
  assert.equal(supportText('unknown'), 'Not tested');
  assert.equal(supportText('weird'), 'Not tested');
});

test('filter: empty query keeps everything, a family match keeps its models', () => {
  assert.equal(filterFamilies(families, '  '), families);
  const a = filterFamilies(families, 'labs');
  assert.deepEqual(
    a.map((f) => f.id),
    ['alpha']
  );
  assert.equal(a[0].models.length, 2);
});

test('filter: a model match keeps only that model; words must all match; params count', () => {
  const r = filterFamilies(families, 'big');
  assert.deepEqual(
    r.map((f) => f.id),
    ['alpha']
  );
  assert.deepEqual(
    r[0].models.map((m) => m.id),
    ['alpha-big']
  );
  assert.deepEqual(
    filterFamilies(families, 'alpha code')[0].models.map((m) => m.id),
    ['alpha-big']
  );
  assert.deepEqual(
    filterFamilies(families, '135m').map((f) => f.id),
    ['beta']
  );
  assert.deepEqual(filterFamilies(families, 'nothing-here'), []);
  assert.deepEqual(
    filterFamilies(families, 'ALPHA-SMALL')[0].models.map((m) => m.id),
    ['alpha-small']
  );
});

test('installed files are listed with their model', () => {
  const got = installedFiles(families);
  assert.equal(got.length, 1);
  assert.equal(got[0].model.id, 'beta-one');
  assert.equal(got[0].variant.quant, 'i2_s');
});

test('a reference is owner/repo with an optional quant, nothing else', () => {
  for (const ok of [
    'a/b',
    'bartowski/SmolLM2-135M-Instruct-GGUF:Q8_0',
    ' a/b:q ',
    'a_b/c.d-e:Q4_K_M',
  ])
    assert.equal(looksLikeRef(ok), true, ok);
  for (const bad of [
    '',
    'a',
    'a/',
    '/b',
    'a/b/c',
    '../b',
    'a/..',
    '-x/y',
    '.a/b',
    'a/b:',
    'a/b:c d',
    'a/b;ls',
    'a b/c',
    'a/b\nc',
    'https://x/y',
    'a/b:Q/4',
  ])
    assert.equal(looksLikeRef(bad), false, JSON.stringify(bad));
});

test('commands: the reference is trimmed, a path is quoted when needed', () => {
  assert.equal(pullCommand(' a/b:Q8_0 '), 'pz pull a/b:Q8_0');
  assert.equal(shellWord('/home/u/models/a/b.gguf'), '/home/u/models/a/b.gguf');
  assert.equal(shellWord('/home/my user/m.gguf'), "'/home/my user/m.gguf'");
  assert.equal(shellWord("/h/it's.gguf"), "'/h/it'\\''s.gguf'");
  assert.equal(runCommand('/m/a b.gguf'), "pz --server --model '/m/a b.gguf'");
});

test('progress text and percent', () => {
  const j = { bytes_done: 2.1e9, bytes_total: 4.9e9, phase: 'downloading' };
  assert.equal(percent(j), 42);
  assert.equal(progressText(j), '42%, 2.1 GB of 4.9 GB');
  assert.equal(percent({ ...j, bytes_total: 0 }), null);
  assert.equal(progressText({ ...j, bytes_total: 0 }), '2.1 GB so far');
  assert.equal(percent({ ...j, bytes_done: 9e9 }), 100);
  assert.equal(percent({ bytes_done: 0, bytes_total: 5, phase: 'ready' }), 100);
  assert.equal(percent({ bytes_done: -5, bytes_total: 5, phase: 'downloading' }), 0);
});

test('speed is smoothed and the estimate is words', () => {
  let s = newSpeed(0, 0);
  assert.equal(speedText(s, 0, 100), '');
  s = updateSpeed(s, 10e6, 1000);
  assert.equal(s.rate, 10e6);
  s = updateSpeed(s, 40e6, 2000); // inst 30 MB/s, smoothed 0.7*10 + 0.3*30 = 16
  assert.equal(Math.round(s.rate / 1e6), 16);
  assert.equal(updateSpeed(s, 50e6, 2050), s); // too soon: unchanged
  assert.equal(updateSpeed(s, 1, 4000).rate, 0); // restarted from less
  assert.equal(speedText(s, 40e6, 40e6 + 16e6 * 120), '16 MB/s, about 2 min left');
  assert.equal(speedText(s, 40e6, 40e6), '16 MB/s');
  assert.equal(durationText(40), '40 s');
  assert.equal(durationText(300), '5 min');
  assert.equal(durationText(3960), '66 min');
  assert.equal(durationText(7260), '2 h 1 min');
});

test('announcements only on phase changes', () => {
  const m = 'Tiny 1B Q8_0';
  assert.equal(announce(undefined, { phase: 'resolving', model: m }), '');
  assert.equal(announce('resolving', { phase: 'downloading', model: m }), `Downloading ${m}`);
  assert.equal(announce('downloading', { phase: 'downloading', model: m }), '');
  assert.equal(announce('downloading', { phase: 'verifying', model: m }), `Checking ${m}`);
  assert.equal(announce('verifying', { phase: 'ready', model: m }), `${m} is ready`);
  assert.equal(announce('downloading', { phase: 'failed', model: m }), `Download of ${m} failed`);
  assert.equal(
    announce('downloading', { phase: 'cancelled', model: m }),
    `Download of ${m} cancelled`
  );
  assert.equal(announce('verifying', { phase: 'downloading', model: m }), '');
});

test('failure text falls back to a sentence with an action', () => {
  assert.equal(failureText({ error: 'The disk is full.' }), 'The disk is full.');
  assert.match(failureText({ error: null }), /Retry/);
  assert.match(failureText({ error: '  ' }), /Retry/);
});

test('phases', () => {
  assert.equal(phaseText('verifying'), 'Checking the file');
  assert.equal(isActive('downloading'), true);
  assert.equal(isActive('ready'), false);
  assert.equal(jobQuery('j1-2'), 'job=j1-2');
  assert.equal(jobQuery('a b&c'), 'job=a%20b%26c');
});
