/**
 * How much each measurement of a line counts towards keeping it, per kind of
 * line. A line's score is the weighted sum of its measurements, squashed to a
 * chance between 0 and 1. The numbers are plain constants: no text, no words,
 * nothing about any particular conversation.
 */
import { FEATURES, GROUPS } from './lines.js';
import type { Feature, Group } from './lines.js';

export type LineWeights = Record<Group, readonly number[]>;

type Named = Partial<Record<Feature, number>>;

/** Turn `{ bias: 1, num: 0.4 }` into the list form the scorer reads. */
export function lineWeights(named: Record<Group, Named>): LineWeights {
  const out = {} as Record<Group, number[]>;
  for (const g of GROUPS) out[g] = FEATURES.map((f) => named[g][f] ?? 0);
  return out;
}

/**
 * Fitted by bench/fit.js on recorded compactions: for each kind of line, a
 * logistic regression of "the summary a model wrote reflects this line" on
 * the line's measurements.
 */
export const LINE_WEIGHTS: LineWeights = lineWeights({
  ask: {
    bias: -0.14, first: 0.36, early: 0.51, last: 0.6, blockShort: 0.12, blockLong: -1.29, short: 0.14, long: -0.67,
    num: 0.03, path: 0.14, code: 0.3, hash: 0.11, quote: -0.07, label: -0.52, tag: -3.2, question: -0.06,
    intro: -0.21, why: -0.7, state: -0.02, error: -0.22, change: 0.09, rule: 0.08, age: -1.33, age2: 0.3, far: -1.75,
    turnsBack: -2.23, newest: 0.12, recent: 0.02, oldest: 0.55, busy: 1.45, fwd: 0.61, fwdUser: 0.49, back: 0.21,
    rare: 0.41,
  },
  reply: {
    bias: -1.14, first: 0.06, early: -0.25, last: 0.01, blockShort: -0.43, blockLong: -0.55, short: -0.13,
    long: -0.98, num: -0.12, path: 1.14, code: -0.28, hash: 0.5, quote: 0.09, label: -0.09, question: 0.4,
    intro: -0.03, table: -0.27, why: -0.42, state: -0.24, error: -0.93, change: -0.34, rule: -0.45, age: -1.98,
    age2: 0.21, turnsBack: -1.5, newest: 0.59, recent: -0.53, oldest: 0.87, busy: 0.58, fwd: 0.49, fwdUser: 0.75,
    back: 0.73, rare: -0.91,
  },
  note: {
    bias: -2.24, first: -0.32, early: -0.07, last: -0.03, blockShort: 0.04, blockLong: 0.56, short: -0.38,
    long: -0.4, num: 0.43, path: 0.63, code: 0.03, hash: 0.46, quote: 0.02, label: 0.17, tag: 0.17, question: -0.37,
    intro: -0.27, table: -0.03, why: -0.05, state: -0.18, error: -0.63, change: -0.09, rule: -0.27, age: -2.66,
    age2: 0.21, turnsBack: -0.77, newest: 0.34, recent: -0.37, oldest: 0.79, busy: -0.37, fwd: 1.53, fwdUser: -0.52,
    back: 1.26, rare: -1.07, said: 0.37,
  },
  call: {
    bias: -1.1, short: 0.16, long: -1, num: -1.2, path: 1.17, code: 0.14, hash: 1.83, quote: 0.18, why: -0.05,
    state: -0.08, error: -0.2, change: -0.81, rule: -0.09, age: -1.02, age2: 0.9, turnsBack: -0.54, newest: -0.37,
    recent: 0.75, oldest: 0.91, busy: -0.6, fwd: -0.56, fwdUser: -0.16, back: 1.83, rare: -2.54, shell: 0.11,
    edit: -0.6, look: 0.05, failed: -1.11, out: -0.87, mutates: -0.03, described: -0.93, reread: -0.1, rerun: 1.7,
    reedit: 0.22,
  },
});
