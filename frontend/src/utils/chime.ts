/** Subtle Web Audio API completion chime & multi-tab deduplication (zero audio asset required). */

const SOUND_STORAGE_KEY = 'contextvault.sound';
const CHIMED_STORAGE_KEY = 'contextvault.chimed';

class CompletionChime {
  private ctx: AudioContext | null = null;

  isEnabled(): boolean {
    try {
      return localStorage.getItem(SOUND_STORAGE_KEY) !== 'off';
    } catch {
      return true;
    }
  }

  setEnabled(enabled: boolean): void {
    try {
      localStorage.setItem(SOUND_STORAGE_KEY, enabled ? 'on' : 'off');
    } catch {
      // ignore storage errors
    }
    if (enabled) this.unlock();
  }

  unlock(): void {
    try {
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AC) return;
      if (!this.ctx) this.ctx = new AC();
      if (this.ctx.state === 'suspended') {
        void this.ctx.resume().catch(() => undefined);
      }
    } catch {
      // ignore browser audio restrictions
    }
  }

  play(): void {
    try {
      this.unlock();
      const ctx = this.ctx;
      if (!ctx || ctx.state !== 'running') return;
      const t0 = ctx.currentTime + 0.02;
      const gainOut = ctx.createGain();
      gainOut.gain.value = 0.09;
      gainOut.connect(ctx.destination);

      for (const [freq, dt] of [[659.25, 0], [987.77, 0.11]] as const) {
        const osc = ctx.createOscillator();
        const env = ctx.createGain();
        const start = t0 + dt;
        osc.type = 'sine';
        osc.frequency.value = freq;
        env.gain.setValueAtTime(0.0001, start);
        env.gain.exponentialRampToValueAtTime(1, start + 0.018);
        env.gain.exponentialRampToValueAtTime(0.0001, start + 0.3);
        osc.connect(env);
        env.connect(gainOut);
        osc.start(start);
        osc.stop(start + 0.32);
      }
    } catch {
      // ignore audio failures
    }
  }

  once(keys: string[]): void {
    if (!keys.length || !this.isEnabled()) return;
    const claim = () => {
      let seen: string[] = [];
      try {
        seen = JSON.parse(localStorage.getItem(CHIMED_STORAGE_KEY) || '[]');
      } catch {
        seen = [];
      }
      if (keys.every(k => seen.includes(k))) return false;
      try {
        localStorage.setItem(CHIMED_STORAGE_KEY, JSON.stringify([...new Set([...keys, ...seen])].slice(0, 80)));
      } catch {
        // ignore storage errors
      }
      return true;
    };
    try {
      if (navigator.locks?.request) {
        void navigator.locks.request('contextvault-chime', async () => {
          if (claim()) this.play();
        }).catch(() => undefined);
      } else if (claim()) {
        this.play();
      }
    } catch {
      // ignore lock/storage failures
    }
  }
}

export const completionChime = new CompletionChime();

export function userStorageKey(prefix: string, identity: string | null | undefined): string {
  const normalized = (identity || 'anonymous').trim().toLowerCase().replace(/[^a-z0-9._@-]+/g, '_');
  return `${prefix}:${normalized}`;
}

export function clearUserBrowserState(identity?: string | null): void {
  try {
    localStorage.removeItem(CHIMED_STORAGE_KEY);
    if (identity) {
      localStorage.removeItem(userStorageKey('contextvault.recent', identity));
    }
  } catch {
    // ignore storage errors
  }
}
