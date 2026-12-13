/**
 * Choosing which lines go into the digest. Every line has a cost (its length)
 * and a worth (how likely it is to be needed, from its measurements). The
 * room is filled with the lines that are worth most per character, counting a
 * line for less when the lines already chosen say the same words. A line can
 * only be shown under the request it belongs to, so the first line taken from
 * a request also pays for that request's opening line.
 */
import type { Lines } from './lines.js';
import type { LineWeights } from './weights.js';

/** Settings of the fill, fixed in a release; the benchmark can override them. */
export const FILL = {
  /** A line's worth grows with its length to this power: 0 treats all lines alike, 1 ignores length. */
  gamma: 0.5,
  /** What a line that says nothing new is still worth, as a share. */
  floor: 0.15,
  /** Characters of the line written for a turn that opens without a request. */
  bareHead: 24,
};

/** How much each line is worth before looking at what else is chosen. */
export function worth(lines: Lines, w: LineWeights): Float64Array {
  const units = lines.units;
  const out = new Float64Array(units.length);
  for (let i = 0; i < units.length; i++) {
    const u = units[i]!;
    const ws = w[u.group];
    let z = 0;
    for (let k = 0; k < ws.length; k++) z += ws[k]! * u.x[k]!;
    const p = 1 / (1 + Math.exp(-z));
    out[i] = p * Math.pow(Math.max(24, u.text.length), FILL.gamma);
  }
  return out;
}

export interface Filled {
  chosen: Uint8Array;
  /** Characters the chosen lines take, with the opening lines of their requests. */
  used: number;
}

/** Fill `room` characters with the lines worth most per character. */
export function fill(lines: Lines, value: Float64Array, room: number): Filled {
  const { units, heads, wordWeight } = lines;
  const n = units.length;
  const chosen = new Uint8Array(n);
  const covered = new Uint8Array(wordWeight.length);
  const stamp = new Int32Array(n);
  // the lines of one turn sit next to each other
  const first = new Int32Array(heads.length).fill(-1);
  const end = new Int32Array(heads.length);
  for (let i = 0; i < n; i++) {
    const ti = units[i]!.ti;
    if (first[ti] === -1) first[ti] = i;
    end[ti] = i + 1;
  }
  const open = new Uint8Array(heads.length);

  const gain = (i: number): number => {
    const ws = units[i]!.words;
    if (ws.length === 0) return value[i]! * FILL.floor;
    let all = 0;
    let fresh = 0;
    for (const id of ws) {
      const x = wordWeight[id]!;
      all += x;
      if (covered[id] === 0) fresh += x;
    }
    return value[i]! * (FILL.floor + (1 - FILL.floor) * (fresh / all));
  };
  const costOf = (i: number): number => {
    const u = units[i]!;
    if (u.head || open[u.ti] === 1) return u.cost;
    const h = heads[u.ti]!;
    return u.cost + (h === -1 ? FILL.bareHead : units[h]!.cost);
  };
  const key = (i: number): number => {
    const u = units[i]!;
    let g = gain(i);
    if (!u.head && open[u.ti] === 0) {
      const h = heads[u.ti]!;
      if (h !== -1) g += gain(h);
    }
    return g / costOf(i);
  };

  // a max-heap of [key, line, stamp]
  const hk: number[] = [];
  const hi: number[] = [];
  const hs: number[] = [];
  const push = (k: number, i: number): void => {
    let at = hk.length;
    hk.push(k);
    hi.push(i);
    hs.push(stamp[i]!);
    while (at > 0) {
      const up = (at - 1) >> 1;
      if (hk[up]! >= hk[at]!) break;
      [hk[up], hk[at]] = [hk[at]!, hk[up]!];
      [hi[up], hi[at]] = [hi[at]!, hi[up]!];
      [hs[up], hs[at]] = [hs[at]!, hs[up]!];
      at = up;
    }
  };
  const pop = (): void => {
    const last = hk.length - 1;
    hk[0] = hk[last]!;
    hi[0] = hi[last]!;
    hs[0] = hs[last]!;
    hk.pop();
    hi.pop();
    hs.pop();
    let at = 0;
    for (;;) {
      const l = 2 * at + 1;
      const r = l + 1;
      let big = at;
      if (l < hk.length && hk[l]! > hk[big]!) big = l;
      if (r < hk.length && hk[r]! > hk[big]!) big = r;
      if (big === at) break;
      [hk[big], hk[at]] = [hk[at]!, hk[big]!];
      [hi[big], hi[at]] = [hi[at]!, hi[big]!];
      [hs[big], hs[at]] = [hs[at]!, hs[big]!];
      at = big;
    }
  };

  for (let i = 0; i < n; i++) push(key(i), i);
  let used = 0;
  const take = (i: number): void => {
    chosen[i] = 1;
    used += units[i]!.cost;
    for (const id of units[i]!.words) covered[id] = 1;
  };
  while (hk.length > 0) {
    const k = hk[0]!;
    const i = hi[0]!;
    const s = hs[0]!;
    pop();
    if (chosen[i] === 1 || s !== stamp[i]) continue;
    // worth nothing here: the latest work already shows it
    if (value[i]! <= 0) continue;
    const now = key(i);
    if (now < k * (1 - 1e-9)) {
      // other lines took some of what it says: put it back where it now belongs
      stamp[i]!++;
      push(now, i);
      continue;
    }
    const cost = costOf(i);
    if (used + cost > room) continue;
    const u = units[i]!;
    if (!u.head && open[u.ti] === 0) {
      const h = heads[u.ti]!;
      if (h === -1) used += FILL.bareHead;
      else if (chosen[h] === 0) take(h);
    }
    take(i);
    if (open[u.ti] === 0) {
      open[u.ti] = 1;
      // the rest of this request no longer has to pay for its opening line
      for (let j = first[u.ti]!; j < end[u.ti]!; j++) {
        if (chosen[j] === 1) continue;
        stamp[j]!++;
        push(key(j), j);
      }
    }
  }
  return { chosen, used };
}
