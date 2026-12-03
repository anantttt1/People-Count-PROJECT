// "Install app": registers the service worker (offline + fast start) and wires the Install button.
//  * Chrome / Edge / Android: uses the browser's own install prompt (beforeinstallprompt).
//  * iPhone / iPad Safari and other browsers have no such prompt, so the button shows the steps.

const isStandalone = () =>
  window.matchMedia('(display-mode: standalone)').matches || window.navigator.standalone === true;

const isIOS = () =>
  /iphone|ipad|ipod/i.test(navigator.userAgent) ||
  (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);

export function initPwa({ button, dialog }) {
  let deferred = null;

  const refresh = () => { button.hidden = isStandalone(); };
  refresh();
  window.matchMedia('(display-mode: standalone)').addEventListener('change', refresh);

  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();          // keep the event so our own button can trigger the prompt
    deferred = e;
    refresh();
  });

  window.addEventListener('appinstalled', () => {
    deferred = null;
    button.hidden = true;
    if (dialog && dialog.open) dialog.close();
  });

  button.addEventListener('click', async () => {
    if (deferred) {
      const promptEvent = deferred;
      deferred = null;           // an install prompt can be used only once
      try {
        promptEvent.prompt();
        const choice = await promptEvent.userChoice;
        if (choice && choice.outcome === 'accepted') button.hidden = true;
      } catch { /* prompt already used or dismissed */ }
      return;
    }
    showHelp(dialog);
  });

  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('/sw.js').catch(() => { /* the app works without it */ });
    });
  }
}

function showHelp(dialog) {
  if (!dialog) return;
  const platform = isIOS() ? 'ios' : /android/i.test(navigator.userAgent) ? 'android' : 'desktop';
  dialog.querySelectorAll('[data-platform]').forEach((el) => { el.hidden = el.dataset.platform !== platform; });
  if (typeof dialog.showModal === 'function') dialog.showModal();
  else dialog.setAttribute('open', '');
}
