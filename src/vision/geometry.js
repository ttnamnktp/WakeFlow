/** Pose/hand math is deliberately separated from MediaPipe to allow other models. */
export function jointAngle(a, b, c) {
  if (![a,b,c].every(p => p && Number.isFinite(p.x) && Number.isFinite(p.y))) return NaN;
  const u = [a.x - b.x, a.y - b.y]; const v = [c.x - b.x, c.y - b.y];
  const lu = Math.hypot(...u); const lv = Math.hypot(...v);
  if (!lu || !lv) return NaN;
  return Math.acos(Math.max(-1, Math.min(1, (u[0]*v[0]+u[1]*v[1])/(lu*lv))))*180/Math.PI;
}
export function estimateExerciseAngle(landmarks, exercise) {
  const [left, right] = exercise === 'squat' ? [[23,25,27],[24,26,28]] : [[11,13,15],[12,14,16]];
  for (const indices of [left,right]) {
    const l = indices.map(n => landmarks[n]);
    if (!l.every(p => p && (p.visibility ?? 1) > 0.55)) continue;
    const angle = jointAngle(...l);
    if (Number.isFinite(angle)) return angle;
  }
  return NaN;
}
export class RepCounter {
  constructor({ low = 105, high = 155, minFrames = 3 } = {}) {
    if (high <= low) throw new Error('high must be greater than low');
    this.low = low; this.high = high; this.minFrames = minFrames;
    this.count = 0; this.phase = 'ready'; this.streak = 0;
  }
  update(angle) {
    if (!Number.isFinite(angle)) { this.streak = 0; return this.count; }
    const valid = this.phase === 'ready' ? angle < this.low : angle > this.high;
    this.streak = valid ? this.streak + 1 : 0;
    if (this.streak >= this.minFrames) {
      this.streak = 0;
      if (this.phase === 'ready') this.phase = 'bent';
      else { this.phase = 'ready'; this.count++; }
    }
    return this.count;
  }
}
/** Approximate raised-finger count; experimental, palm toward camera. */
export function estimateFingers(hand) {
  if (!Array.isArray(hand) || hand.length < 21) return null;
  let count = 0;
  for (const [mcp, pip, tip] of [[5,6,8],[9,10,12],[13,14,16],[17,18,20]]) {
    if (jointAngle(hand[mcp], hand[pip], hand[tip]) > 155) count++;
  }
  // Thumb uses a separate extension test and is intentionally conservative.
  if (jointAngle(hand[2], hand[3], hand[4]) > 160 &&
      Math.hypot(hand[4].x-hand[5].x,hand[4].y-hand[5].y) >
      1.1*Math.hypot(hand[3].x-hand[5].x,hand[3].y-hand[5].y)) count++;
  return count;
}
