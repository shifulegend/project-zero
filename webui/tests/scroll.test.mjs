import test from 'node:test';
import assert from 'node:assert/strict';
import { isNearBottom, BOTTOM_THRESHOLD_PX } from '../.test-build/scroll.js';

const view = (scrollTop) => ({ scrollHeight: 2000, clientHeight: 500, scrollTop });

test('exactly at the bottom follows the stream', () => {
  assert.equal(isNearBottom(view(1500)), true);
});

test('a few lines above the bottom still follows', () => {
  assert.equal(isNearBottom(view(1500 - (BOTTOM_THRESHOLD_PX - 1))), true);
});

test('at or beyond the threshold the reader is not yanked back', () => {
  assert.equal(isNearBottom(view(1500 - BOTTOM_THRESHOLD_PX)), false);
  assert.equal(isNearBottom(view(0)), false);
});

test('content shorter than the view counts as at the bottom', () => {
  assert.equal(isNearBottom({ scrollHeight: 300, clientHeight: 500, scrollTop: 0 }), true);
});

test('the threshold is adjustable', () => {
  assert.equal(isNearBottom(view(1400), 200), true);
  assert.equal(isNearBottom(view(1400), 50), false);
});
