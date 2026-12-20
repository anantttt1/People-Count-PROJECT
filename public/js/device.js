// Picks the starting AI mode for this device. Pure functions (no DOM access) so they can be unit-tested in Node.

/** True for phones and small touch tablets, where the lighter Fast model is the better first choice. */
export function isPhoneLike({ userAgent = '', userAgentDataMobile = false, maxTouchPoints = 0, coarsePointer = false, screenMin = 0 } = {}) {
  if (userAgentDataMobile === true) return true;
  if (/Android|iPhone|iPod|iPad|Mobile|Windows Phone/i.test(userAgent)) return true;
  if (/Macintosh/i.test(userAgent) && maxTouchPoints > 1) return true;          // iPadOS pretends to be a Mac
  return coarsePointer && screenMin > 0 && screenMin < 820;                      // touch-only small screen
}

/** 'fast' for phones and weak machines, otherwise 'accurate'. The app then adapts to the measured speed. */
export function pickStartMode(info = {}) {
  const { hardwareConcurrency = 8, deviceMemory = 8 } = info;
  if (isPhoneLike(info)) return 'fast';
  if (hardwareConcurrency <= 2 || deviceMemory <= 2) return 'fast';
  return 'accurate';
}

/** Reads what the browser says about this device. */
export function readDevice(win = globalThis) {
  const nav = win.navigator || {};
  let coarsePointer = false;
  try { coarsePointer = !!(win.matchMedia && win.matchMedia('(pointer: coarse)').matches && !win.matchMedia('(any-pointer: fine)').matches); } catch { /* ignore */ }
  const scr = win.screen || {};
  return {
    userAgent: nav.userAgent || '',
    userAgentDataMobile: !!(nav.userAgentData && nav.userAgentData.mobile),
    maxTouchPoints: nav.maxTouchPoints || 0,
    coarsePointer,
    screenMin: Math.min(scr.width || 0, scr.height || 0),
    hardwareConcurrency: nav.hardwareConcurrency || 4,
    deviceMemory: nav.deviceMemory || 8,
  };
}
