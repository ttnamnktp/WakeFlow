/** Pure task-sequencing state machine. No UI, camera, AI or browser dependencies. */
export class MissionEngine {
  constructor(tasks, onState = () => {}) {
    if (!Array.isArray(tasks) || tasks.length === 0) throw new Error('Select at least one task');
    this.tasks = tasks.map(t => ({ type: t.type, config: structuredClone(t.config ?? {}) }));
    this.onState = onState;
    this.status = 'idle';
    this.index = -1;
  }
  snapshot() { return { status: this.status, index: this.index, total: this.tasks.length, current: this.tasks[this.index] ?? null }; }
  #emit() { this.onState(this.snapshot()); }
  start() {
    if (this.status !== 'idle') throw new Error('Mission already started');
    this.status = 'running'; this.index = 0; this.#emit();
  }
  completeCurrent() {
    if (this.status !== 'running') return false;
    this.index++;
    if (this.index === this.tasks.length) this.status = 'completed';
    this.#emit();
    return true;
  }
  abort() {
    if (this.status === 'completed' || this.status === 'aborted') return false;
    this.status = 'aborted'; this.#emit();
    return true;
  }
}
