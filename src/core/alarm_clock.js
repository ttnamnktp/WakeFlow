/** Browser-only demo clock. Do NOT use as a production alarm scheduler. */
export function nextAlarmTime(hhmm, from = new Date()) {
  if (!/^([01]\d|2[0-3]):[0-5]\d$/.test(hhmm)) throw new Error('Invalid alarm time');
  const [hours, minutes] = hhmm.split(':').map(Number);
  const target = new Date(from.getTime());
  target.setHours(hours, minutes, 0, 0);
  if (target <= from) target.setDate(target.getDate() + 1);
  return target;
}
export class DemoAlarmScheduler {
  #interval = null;
  #target = null;
  #callback = null;
  arm(hhmm, onFire) {
    this.cancel();
    this.#target = nextAlarmTime(hhmm);
    this.#callback = onFire;
    this.#interval = setInterval(() => {
      if (Date.now() >= this.#target.getTime()) {
        const cb = this.#callback;
        this.cancel();
        cb?.();
      }
    }, 500);
    return new Date(this.#target);
  }
  cancel() {
    if (this.#interval !== null) clearInterval(this.#interval);
    this.#interval = null;
    this.#target = null;
    this.#callback = null;
  }
}
export class AlarmSound {
  constructor() { this.ctx = null; this.ticker = null; }
  async unlock() {
    this.ctx ??= new (window.AudioContext || window.webkitAudioContext)();
    await this.ctx.resume();
  }
  async start() {
    await this.unlock();
    this.stop();
    const beep = () => {
      if (!this.ctx || this.ctx.state !== 'running') return;
      const oscillator = this.ctx.createOscillator();
      const gain = this.ctx.createGain();
      oscillator.type = 'sine'; oscillator.frequency.value = 740;
      gain.gain.value = 0.04; // deliberately gentle; user volume remains in control
      oscillator.connect(gain).connect(this.ctx.destination);
      oscillator.start(); oscillator.stop(this.ctx.currentTime + 0.18);
    };
    beep(); this.ticker = setInterval(beep, 1000);
  }
  stop() { if (this.ticker) clearInterval(this.ticker); this.ticker = null; }
}
