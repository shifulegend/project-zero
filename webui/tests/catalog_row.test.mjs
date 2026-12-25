// The logic of one Models row (src/lib/catalogRow.ts): the one button in every state, the line
// under the name, the chosen file and the Hidden group (issue #150, section 3.6).
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  allModels,
  chosenVariant,
  hiddenCounts,
  hiddenText,
  isHidden,
  jobFor,
  machineLine,
  rowLine,
  rowSlot,
  runLine,
  wontFit,
} from '../.test-build/catalogRow.js';

const v = (quant, bytes, extra = {}) => ({
  quant,
  file: `tiny-${quant}.gguf`,
  ref: `acme/tiny-GGUF:${quant}`,
  pull: `tiny-1b:${quant}`,
  cpu: 'runs',
  cpu_note: null,
  bytes,
  min_ram_gb: null,
  fit: { state: 'fits', need_bytes: 1.5e9, free_bytes: 9.8e9, disk_ok: true },
  installed: false,
  recommended: false,
  ...extra,
});
const model = (variants, extra = {}) => ({
  id: 'tiny-1b',
  name: 'Tiny 1B',
  repo: 'acme/tiny-GGUF',
  params: 1e9,
  context_length: 4096,
  tags: ['chat'],
  license: { spdx: 'mit', url: null },
  gated: false,
  support: 'tested',
  recommended: 'Q4_K_M',
  variants,
  ...extra,
});
const two = () => model([v('Q4_K_M', 1.2e9, { recommended: true }), v('Q8_0', 2e9)]);
const job = (phase, extra = {}) => ({
  job: 'j1',
  ref: 'tiny-1b:Q4_K_M',
  phase,
  position: null,
  bytes_done: 412e6,
  bytes_total: 1.2e9,
  error: null,
  ...extra,
});

test('chosen file: the picked quant, else the recommended one, else the first', () => {
  const m = two();
  assert.equal(chosenVariant(m, null).quant, 'Q4_K_M');
  assert.equal(chosenVariant(m, 'Q8_0').quant, 'Q8_0');
  assert.equal(chosenVariant(m, 'nope').quant, 'Q4_K_M');
  assert.equal(chosenVariant(model([v('A', 1), v('B', 2)]), null).quant, 'A');
});

test('not downloaded: Download with the size; the name carries model and size', () => {
  const m = two();
  const s = rowSlot(m, m.variants[0], undefined, true);
  assert.deepEqual(s, {
    action: 'download',
    label: 'Download 1.2 GB',
    name: 'Download Tiny 1B, 1.2 GB',
    blocked: '',
  });
});

test('another file picked relabels the one button', () => {
  const m = two();
  const s = rowSlot(m, m.variants[1], undefined, true);
  assert.equal(s.label, 'Download Q8_0, 2.0 GB');
  assert.equal(s.name, 'Download Tiny 1B Q8_0, 2.0 GB');
});

test('a file that cannot be used here reads Download anyway', () => {
  const big = v('Q8_0', 9e9, {
    recommended: true,
    fit: { state: 'too large', need_bytes: 11e9, free_bytes: 9.8e9, disk_ok: true },
  });
  const m = model([big]);
  assert.equal(rowSlot(m, big, undefined, true).label, 'Download anyway 9.0 GB');
  const noAvx = v('Q4_K_M', 1e9, { recommended: true, cpu: 'no' });
  assert.equal(wontFit(noAvx), true);
  assert.equal(wontFit(v('I2_S', 1e9, { cpu: 'slower' })), false);
});

test('the button follows the download through every state', () => {
  const m = two();
  const f = m.variants[0];
  const at = (phase, extra) => rowSlot(m, f, job(phase, extra), true);
  assert.equal(at('resolving').label, 'Stop');
  assert.equal(at('downloading').action, 'stop');
  assert.equal(at('verifying').action, 'stop');
  assert.equal(at('cancelled').label, 'Resume');
  assert.equal(at('cancelled').name, 'Resume Tiny 1B, 1.2 GB');
  assert.equal(at('failed').label, 'Retry');
  // A job for the other file does not change this file's button.
  assert.equal(rowSlot(m, f, job('downloading', { ref: 'tiny-1b:Q8_0' }), true).action, 'download');
});

test('downloaded: Copy run command, which works even when downloads are off', () => {
  const f = v('Q4_K_M', 1.2e9, { recommended: true, installed: true });
  const s = rowSlot(model([f]), f, undefined, false);
  assert.equal(s.action, 'copy');
  assert.equal(s.label, 'Copy run command');
  assert.equal(s.blocked, '');
  assert.equal(runLine(f), 'pz run acme/tiny-GGUF:Q4_K_M --server');
});

test('downloads off: the button stays and says why', () => {
  const m = two();
  const s = rowSlot(m, m.variants[0], undefined, false);
  assert.equal(s.action, 'download');
  assert.match(s.blocked, /turned off/);
});

test('the line under the name, state by state', () => {
  const m = two();
  const f = m.variants[0];
  assert.equal(
    rowLine(m, f, undefined),
    'Q4_K_M, 1.2 GB. Memory: fits (needs about 2 GB of 10 GB free).'
  );
  assert.equal(rowLine(m, f, job('downloading')), '34%, 412 MB of 1.2 GB');
  assert.equal(rowLine(m, f, job('verifying')), 'Checking the file…');
  assert.equal(rowLine(m, f, job('cancelled')), 'Stopped. 412 MB of 1.2 GB kept.');
  const bad = job('failed', {
    error: 'The file does not match its expected SHA-256, so it was deleted.',
  });
  assert.equal(
    rowLine(m, f, bad),
    'Failed: The file does not match its expected SHA-256, so it was deleted.'
  );
  const slow = v('I2_S', 1e9, {
    cpu: 'slower',
    cpu_note: 'runs here, but much slower without AVX2',
  });
  assert.match(
    rowLine(model([slow]), slow, undefined),
    /Runs here, but much slower without AVX2\.$/
  );
  const done = v('Q4_K_M', 1e9, { installed: true });
  assert.equal(
    rowLine(model([done]), done, undefined),
    'Downloaded and verified. Run: pz run acme/tiny-GGUF:Q4_K_M --server'
  );
});

test('the row shows the newest download of any of its files', () => {
  const m = two();
  const list = [job('downloading', { job: 'j2', ref: 'tiny-1b:Q8_0' }), job('failed')];
  assert.equal(jobFor(m, list).job, 'j2');
  assert.equal(jobFor(m, [job('downloading', { ref: 'other:Q4_K_M' })]), undefined);
});

test('hidden rows: recommended file unusable, nothing downloaded or downloading', () => {
  const big = v('Q8_0', 9e9, {
    recommended: true,
    fit: { state: 'too large', need_bytes: 11e9, free_bytes: 9.8e9, disk_ok: true },
  });
  const cpu = v('Q4_K_M', 1e9, { recommended: true, cpu: 'no' });
  const a = model([big], { id: 'a' });
  const b = model([cpu], { id: 'b' });
  assert.equal(isHidden(a, undefined), true);
  assert.equal(isHidden(b, undefined), true);
  assert.equal(isHidden(two(), undefined), false);
  assert.equal(isHidden(a, job('downloading')), false);
  assert.equal(isHidden(model([{ ...big, installed: true }]), undefined), false);
  const c = hiddenCounts([a, b, b]);
  assert.deepEqual(c, { tooLarge: 1, cpu: 2 });
  assert.equal(hiddenText(c), 'Hidden: 1 too large, 2 need AVX2');
  assert.equal(hiddenText({ tooLarge: 0, cpu: 1 }), 'Hidden: 1 needs AVX2');
  assert.equal(hiddenText({ tooLarge: 0, cpu: 0 }), '');
});

test('the machine line names memory and AVX2 only where it applies', () => {
  assert.equal(
    machineLine({ machine: { free_ram_bytes: 9.8e9, avx2: true } }),
    'This computer: 9.8 GB memory free, AVX2.'
  );
  assert.equal(
    machineLine({ machine: { free_ram_bytes: 9.8e9, avx2: false } }),
    'This computer: 9.8 GB memory free, no AVX2.'
  );
  assert.equal(
    machineLine({ machine: { free_ram_bytes: null, avx2: null } }),
    'This computer: free memory unknown.'
  );
  assert.equal(allModels([{ models: [1, 2] }, { models: [3] }]).length, 3);
});

// A server started without --model (issue #153): a downloaded file is used from its row.
test('no model loaded: a downloaded file offers Use', () => {
  const m = model([v('Q4_K_M', 1.2e9, { recommended: true, installed: true })]);
  const file = m.variants[0];
  const none = { phase: 'none', name: null, error: null };
  assert.equal(rowSlot(m, file, undefined, true, none).action, 'use');
  assert.equal(rowSlot(m, file, undefined, false, none).blocked, '', 'loading needs no download');
  assert.equal(rowLine(m, file, undefined, none), 'Downloaded and verified.');
});

test('while loading and once loaded the row says so', () => {
  const m = model([v('Q4_K_M', 1.2e9, { recommended: true, installed: true })]);
  const file = m.variants[0];
  const mine = { phase: 'loading', name: 'tiny-1b:Q4_K_M', error: null };
  const other = { phase: 'loading', name: 'other:Q8_0', error: null };
  assert.equal(rowSlot(m, file, undefined, true, mine).label, 'Loading…');
  assert.ok(rowSlot(m, file, undefined, true, mine).blocked);
  assert.ok(rowSlot(m, file, undefined, true, other).blocked);
  const used = rowSlot(m, file, undefined, true, { ...mine, phase: 'ready' });
  assert.equal(used.label, 'In use');
  assert.ok(used.blocked);
  const rest = rowSlot(m, file, undefined, true, { ...other, phase: 'ready' });
  assert.equal(rest.action, 'copy', 'another model is in use: the command, as before');
});

test('a server started with --model keeps the run command', () => {
  const m = model([v('Q4_K_M', 1.2e9, { recommended: true, installed: true })]);
  assert.equal(rowSlot(m, m.variants[0], undefined, true, undefined).action, 'copy');
});

test('no model loaded: the row acts on the downloaded file, not the recommended one', () => {
  const m = model([v('Q4_K_M', 1.2e9, { recommended: true }), v('Q8_0', 2e9, { installed: true })]);
  assert.equal(chosenVariant(m, null, true).quant, 'Q8_0');
  assert.equal(chosenVariant(m, 'Q4_K_M', true).quant, 'Q4_K_M', 'a picked file stays picked');
  assert.equal(chosenVariant(m, null).quant, 'Q4_K_M', 'otherwise the recommended one');
});
