/**
 * Where the latest request stands: the files it changed, and what was run
 * after the last change. Whoever picks the work up needs this before anything
 * else, and it is what a line-by-line pick tends to lose: the one edit among
 * forty lookups. Found by rule from the tool calls; nothing here reads the
 * output for meaning.
 */
import { inputCommand, inputPaths, isScratch, opOf, shellEffect } from './ledger.js';
import type { ShellChange } from './ledger.js';
import type { CallInfo, Turn } from './turns.js';

export interface WorkCall {
  call: CallInfo;
  /** The shell command, when the call runs one. */
  cmd: string | undefined;
  /** Files of the work the call changed: no scratch files, no captured output. `*` is the whole tree. */
  changed: string[];
  /** The same changes as a shell command made them, with the script behind each when there is one. */
  effects: ShellChange[];
  /** It ran a program, as opposed to only looking or only changing files. */
  ran: boolean;
}

export interface Work {
  /** Number of the request. */
  turn: number;
  /** Calls that changed files and whose change still stands, oldest first. */
  changes: WorkCall[];
  /** Changes a later checkout or stash put back, so they are not listed. */
  undone: number;
  /** What was run after the last change (everything that was run, when nothing was changed), oldest first. */
  checks: WorkCall[];
}

const tidy = (p: string): string => p.replace(/^(?:\.\/)+/, '');
/** Two spellings of one file: equal, or one is the end of the other. */
function samePath(a: string, b: string): boolean {
  const x = tidy(a);
  const y = tidy(b);
  return x === y || x.endsWith('/' + y) || y.endsWith('/' + x);
}

/** The state of the latest request, or undefined when it changed nothing and ran nothing. */
export function buildWork(turns: readonly Turn[]): Work | undefined {
  const t = turns[turns.length - 1];
  if (t === undefined || t.calls.length === 0) return undefined;
  let standing: WorkCall[] = [];
  const stashed: WorkCall[][] = [];
  const runs: { at: number; w: WorkCall }[] = [];
  let made = 0;
  let lastChange = -1;

  t.calls.forEach((call, at) => {
    const cmd = inputCommand(call.name, call.input);
    const w: WorkCall = { call, cmd, changed: [], effects: [], ran: false };
    const reverted: string[] = [];
    let restores = false;
    if (cmd !== undefined) {
      const eff = shellEffect(cmd);
      w.ran = eff.ran;
      for (const ch of eff.changes) {
        if (ch.op === 'capture' || (ch.path !== '*' && isScratch(ch.path))) continue;
        w.changed.push(ch.path);
        w.effects.push(ch);
        if (ch.op === 'revert') reverted.push(ch.path);
        else if (ch.op === 'restore') restores = true;
      }
    } else {
      const op = opOf(call.name, call.input);
      // an edit tool that failed changed nothing
      if ((op === 'edit' || op === 'write') && !call.error) w.changed = inputPaths(call.input).filter((p) => !isScratch(p));
      else if (op === 'run') w.ran = true;
    }
    if (restores && reverted.indexOf('*') !== -1) {
      // set aside and put back in one command (`git stash && … && git stash pop`): nothing changed
      w.changed = [];
      w.effects = [];
    }
    if (w.ran) runs.push({ at, w });
    if (w.changed.length === 0) return;
    lastChange = at;
    made++;
    if (restores) {
      // `git stash pop`: what was set aside is back, and the pair of commands cancels out
      const back = stashed.pop();
      if (back !== undefined) {
        standing = back;
        made -= 2;
      } else standing.push(w);
    } else if (reverted.indexOf('*') !== -1) {
      stashed.push(standing);
      standing = [w];
    } else if (reverted.length > 0) {
      // a file put back: the earlier changes to it no longer stand
      standing = standing.filter((s) => !s.changed.every((p) => p !== '*' && reverted.some((r) => samePath(r, p))));
      standing.push(w);
    } else standing.push(w);
  });

  const checks = runs.filter((r) => r.at > lastChange).map((r) => r.w);
  if (standing.length === 0 && checks.length === 0) return undefined;
  return { turn: t.n, changes: standing, undone: Math.max(0, made - standing.length), checks };
}
