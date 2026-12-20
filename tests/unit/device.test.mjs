import test from 'node:test';
import assert from 'node:assert/strict';
import { isPhoneLike, pickStartMode, readDevice } from '../../public/js/device.js';

const IPHONE = 'Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Mobile/15E148 Safari/604.1';
const ANDROID = 'Mozilla/5.0 (Linux; Android 14; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Mobile Safari/537.36';
const WINDOWS = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36';
const MAC = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15';

test('phones start in Fast mode', () => {
  assert.equal(pickStartMode({ userAgent: IPHONE }), 'fast');
  assert.equal(pickStartMode({ userAgent: ANDROID }), 'fast');
  assert.equal(pickStartMode({ userAgent: WINDOWS, userAgentDataMobile: true }), 'fast');
});

test('an iPad that pretends to be a Mac is still treated as a touch device', () => {
  assert.equal(isPhoneLike({ userAgent: MAC, maxTouchPoints: 5 }), true);
  assert.equal(isPhoneLike({ userAgent: MAC, maxTouchPoints: 0 }), false);
});

test('laptops and desktops start in Accurate mode', () => {
  assert.equal(pickStartMode({ userAgent: WINDOWS, hardwareConcurrency: 8, deviceMemory: 8 }), 'accurate');
  assert.equal(pickStartMode({ userAgent: MAC }), 'accurate');
  assert.equal(pickStartMode({}), 'accurate');
});

test('a very weak machine (2 cores or 2 GB) starts in Fast mode', () => {
  assert.equal(pickStartMode({ userAgent: WINDOWS, hardwareConcurrency: 2 }), 'fast');
  assert.equal(pickStartMode({ userAgent: WINDOWS, deviceMemory: 2 }), 'fast');
});

test('a small touch-only screen counts as phone-like, a big one or one with a mouse does not', () => {
  assert.equal(isPhoneLike({ userAgent: WINDOWS, coarsePointer: true, screenMin: 600 }), true);
  assert.equal(isPhoneLike({ userAgent: WINDOWS, coarsePointer: true, screenMin: 1080 }), false);
  assert.equal(isPhoneLike({ userAgent: WINDOWS, coarsePointer: false, screenMin: 600 }), false);
});

test('readDevice copes with a browser that exposes almost nothing', () => {
  const d = readDevice({});
  assert.equal(d.userAgent, '');
  assert.equal(d.userAgentDataMobile, false);
  assert.equal(pickStartMode(d), 'accurate');
  const e = readDevice({ navigator: { userAgent: ANDROID, hardwareConcurrency: 8, userAgentData: { mobile: true } }, screen: { width: 412, height: 915 }, matchMedia: () => { throw new Error('no'); } });
  assert.equal(e.screenMin, 412);
  assert.equal(pickStartMode(e), 'fast');
});
