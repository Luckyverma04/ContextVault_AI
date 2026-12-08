export function applyTheme(theme: 'sunrise' | 'sunset', root: { dataset: DOMStringMap }, storage: Pick<Storage, 'setItem'>) {
  root.dataset.theme = theme;
  try { storage.setItem('contextvault.theme', theme); } catch { /* Storage can be disabled. */ }
}

export function scheduleDismiss(callback: () => void, schedule = window.setTimeout.bind(window)) {
  return schedule(callback, 5000);
}

export function cancelDismiss(timerId: number, clear = window.clearTimeout.bind(window)) {
  clear(timerId);
}

export function clearDismissTimers(timers: Map<string, number>, clear = window.clearTimeout.bind(window)) {
  for (const timerId of timers.values()) cancelDismiss(timerId, clear);
  timers.clear();
}
