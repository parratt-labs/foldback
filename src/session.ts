/// <reference types="node" />
/**
 * Reads Claude Code's session transcripts from disk, for the `foldback`
 * command. Node only: the rest of the package runs anywhere.
 */
import { closeSync, openSync, readSync, readdirSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { isObj } from './normalize.js';

type Obj = Record<string, unknown>;

// ---------- reading files ----------

const CHUNK = 1 << 23;
const OPEN_BRACE = 123;

/**
 * Calls `each` with every line of a file, until it returns false. The file is
 * read a chunk at a time, so a transcript of any size is held a line at a
 * time. A line is only good for the length of the call. Returns the bytes read.
 */
export function eachLine(file: string, each: (line: Buffer) => boolean | void): number {
  const fd = openSync(file, 'r');
  let bytes = 0;
  try {
    const buf = Buffer.allocUnsafe(CHUNK);
    let rest: Buffer | undefined;
    for (;;) {
      const n = readSync(fd, buf, 0, CHUNK, null);
      if (n === 0) break;
      bytes += n;
      const chunk = buf.subarray(0, n);
      let start = 0;
      for (;;) {
        const nl = chunk.indexOf(10, start);
        if (nl === -1) break;
        const piece = chunk.subarray(start, nl);
        const line = rest === undefined ? piece : Buffer.concat([rest, piece]);
        rest = undefined;
        start = nl + 1;
        if (line.length > 0 && each(line) === false) return bytes;
      }
      if (start < n) {
        // the chunk is reused, so the unfinished line is copied out of it
        const piece = Buffer.from(chunk.subarray(start));
        rest = rest === undefined ? piece : Buffer.concat([rest, piece]);
      }
    }
    if (rest !== undefined && rest.length > 0) each(rest);
  } finally {
    closeSync(fd);
  }
  return bytes;
}

/**
 * Like `eachLine`, for the lines that hold `needle` only. The rest of the file
 * is searched but never split into lines, which is what makes a pass over
 * gigabytes of transcripts quick.
 */
export function eachLineWith(file: string, needle: Buffer, each: (line: Buffer) => boolean | void): number {
  const fd = openSync(file, 'r');
  let bytes = 0;
  try {
    const buf = Buffer.allocUnsafe(CHUNK);
    let rest: Buffer | undefined;
    for (;;) {
      const n = readSync(fd, buf, 0, CHUNK, null);
      if (n === 0) break;
      bytes += n;
      const chunk = rest === undefined ? buf.subarray(0, n) : Buffer.concat([rest, buf.subarray(0, n)]);
      rest = undefined;
      // only whole lines are searched; what follows the last line break waits for the next chunk
      const lastBreak = chunk.lastIndexOf(10);
      let from = 0;
      while (from <= lastBreak) {
        const hit = chunk.indexOf(needle, from);
        if (hit === -1 || hit > lastBreak) break;
        const start = chunk.lastIndexOf(10, hit) + 1;
        const end = chunk.indexOf(10, hit);
        if (each(chunk.subarray(start, end)) === false) return bytes;
        from = end + 1;
      }
      if (lastBreak + 1 < chunk.length) rest = Buffer.from(chunk.subarray(lastBreak + 1));
    }
    if (rest !== undefined && rest.indexOf(needle) !== -1) each(rest);
  } finally {
    closeSync(fd);
  }
  return bytes;
}

export function parseLine(line: Buffer): Obj | undefined {
  if (line[0] !== OPEN_BRACE) return undefined;
  try {
    const r: unknown = JSON.parse(line.toString('utf8'));
    return isObj(r) ? r : undefined;
  } catch {
    return undefined;
  }
}

// ---------- Claude Code sessions ----------

/** The kinds of transcript record that make up the conversation. The rest is the app's own bookkeeping. */
const CONVERSATION = new Set<unknown>(['user', 'assistant', 'system', 'attachment']);

const isBoundary = (r: Obj): boolean => r.type === 'system' && r.subtype === 'compact_boundary';

/** The messages a compaction kept word for word. A newer Claude Code writes them again after the marker. */
function keptUuids(boundary: Obj): Set<string> {
  const cm = isObj(boundary.compactMetadata) ? boundary.compactMetadata : {};
  const pm = isObj(cm.preservedMessages) ? cm.preservedMessages : {};
  return new Set(Array.isArray(pm.uuids) ? pm.uuids.filter((u): u is string => typeof u === 'string') : []);
}

/** What the rest of this file reads of a record. Tool results are stored twice in a transcript; the second copy is dropped here. */
function slim(r: Obj): Obj {
  const out: Obj = { type: r.type };
  for (const k of ['subtype', 'uuid', 'logicalParentUuid', 'isMeta', 'isCompactSummary', 'message', 'compactMetadata', 'timestamp']) {
    if (r[k] !== undefined) out[k] = r[k];
  }
  if (isObj(r.attachment) && r.attachment.type === 'queued_command') out.attachment = r.attachment;
  return out;
}

/** The conversation records of one transcript file, in order. Sub-agent records are left out. */
function loadRecords(file: string): { recs: Obj[]; bytes: number } {
  const recs: Obj[] = [];
  const bytes = eachLine(file, (line) => {
    const r = parseLine(line);
    if (r !== undefined && r.isSidechain !== true && CONVERSATION.has(r.type)) recs.push(slim(r));
  });
  return { recs, bytes };
}

export interface SessionFile {
  file: string;
  /** When it was last written, and when it was created, in milliseconds. */
  mtime: number;
  born: number;
  size: number;
}

/** The session transcripts in one project folder, sub-agent transcripts (which sit in folders below) left out. */
export function sessionFiles(dir: string): SessionFile[] {
  const out: SessionFile[] = [];
  let names: string[];
  try {
    names = readdirSync(dir);
  } catch {
    return out;
  }
  for (const name of names) {
    if (!name.endsWith('.jsonl')) continue;
    const file = join(dir, name);
    try {
      const st = statSync(file);
      if (st.isFile() && st.size > 0) out.push({ file, mtime: st.mtimeMs, born: st.birthtimeMs, size: st.size });
    } catch {
      // gone since it was listed
    }
  }
  return out;
}

/** The first conversation record of a file: a compaction marker when the file carries an earlier one on. */
function firstRecord(file: string): Obj | undefined {
  let first: Obj | undefined;
  eachLine(file, (line) => {
    const r = parseLine(line);
    if (r === undefined || r.isSidechain === true || !CONVERSATION.has(r.type)) return true;
    first = r;
    return false;
  });
  return first;
}

/** How much of a folder's other transcripts is read in search of an earlier file before the search gives up. */
const SEARCH_BYTES = 3e9;

/**
 * The transcript in `dir` that holds the original of record `uuid`: the file a
 * continued session carries on from. `when` is the time on the marker the
 * later file opens with. The earlier file was there by then and was written
 * to around then or after, so files like that are read first; the others
 * follow, nearest in time first, until SEARCH_BYTES have been read.
 */
function findParent(dir: string, uuid: string, when: number, skip: ReadonlySet<string>): string | undefined {
  const needle = Buffer.from(`"uuid":"${uuid}"`);
  const all = sessionFiles(dir).filter((f) => !skip.has(f.file));
  const alive = (f: SessionFile): boolean => f.born <= when + 60_000 && f.mtime >= when - 900_000;
  const order = [
    ...all.filter(alive).sort((a, b) => b.born - a.born),
    ...all.filter((f) => !alive(f)).sort((a, b) => Math.abs(a.mtime - when) - Math.abs(b.mtime - when)),
  ];
  let room = SEARCH_BYTES;
  for (const f of order) {
    if (!alive(f)) {
      if (room <= 0) break;
      room -= f.size;
    }
    // a file that opens with a compaction marker repeats the messages that compaction kept: a copy, not the original
    const first = firstRecord(f.file);
    if (first !== undefined && isBoundary(first) && keptUuids(first).has(uuid)) continue;
    let found = false;
    eachLineWith(f.file, needle, (line) => {
      const r = parseLine(line);
      found = r !== undefined && r.uuid === uuid && r.isSidechain !== true && CONVERSATION.has(r.type);
      return !found;
    });
    if (found) return f.file;
  }
  return undefined;
}

export interface Session {
  /** Every conversation record so far, across all the files of the session: the full original history. */
  records: Obj[];
  /** A record's uuid -> how many records the history held once it was read. */
  at: Map<string, number>;
  files: string[];
  bytes: number;
}

/**
 * Reads a whole Claude Code session. A newer Claude Code starts a new file at
 * each compaction, which opens with the compaction marker, the summary and
 * copies of the messages it kept. This follows the markers back through the
 * earlier files, so what comes out is the full original history, with none of
 * the summaries and nothing twice.
 */
export function readSession(file: string, seen: Set<string> = new Set()): Session {
  seen.add(file);
  const { recs, bytes } = loadRecords(file);
  let before: Session = { records: [], at: new Map(), files: [], bytes: 0 };
  const first = recs[0];
  if (first !== undefined && isBoundary(first) && typeof first.logicalParentUuid === 'string') {
    const cut = first.logicalParentUuid;
    const when = typeof first.timestamp === 'string' ? Date.parse(first.timestamp) : NaN;
    const parent = findParent(dirname(file), cut, Number.isFinite(when) ? when : statSync(file).mtimeMs, seen);
    if (parent !== undefined) {
      const earlier = readSession(parent, seen);
      const n = earlier.at.get(cut);
      if (n !== undefined) {
        const at = new Map<string, number>();
        for (const [u, i] of earlier.at) if (i <= n) at.set(u, i);
        before = { records: earlier.records.slice(0, n), at, files: earlier.files, bytes: earlier.bytes };
      }
    }
  }
  const { records, at } = before;
  for (const r of recs) {
    const uuid = typeof r.uuid === 'string' ? r.uuid : undefined;
    // A record already in the history is a copy: Claude Code writes the messages a compaction kept
    // again after its marker, and a resumed session repeats what it resumed from.
    if (uuid !== undefined && at.has(uuid)) continue;
    if (r.type === 'system') {
      if (uuid !== undefined && !isBoundary(r)) at.set(uuid, records.length);
      continue;
    }
    // the summary a compaction wrote stands in for messages this history still has
    if (r.type === 'user' && r.isCompactSummary === true) continue;
    if (r.type !== 'attachment' || r.attachment !== undefined) records.push(r);
    if (uuid !== undefined) at.set(uuid, records.length);
  }
  return { records, at, files: [...before.files, file], bytes: before.bytes + bytes };
}

export const projectsDir = (): string => join(process.env.CLAUDE_CONFIG_DIR ?? join(homedir(), '.claude'), 'projects');

export function projectDirs(): string[] {
  const root = projectsDir();
  try {
    return readdirSync(root, { withFileTypes: true })
      .filter((d) => d.isDirectory())
      .map((d) => join(root, d.name));
  } catch {
    return [];
  }
}

const newest = (files: readonly SessionFile[]): SessionFile | undefined =>
  files.reduce<SessionFile | undefined>((best, f) => (best === undefined || f.mtime > best.mtime ? f : best), undefined);

/** Claude Code names a project's folder after the path it was started in, every other character turned into a dash. */
const projectFolder = (cwd: string): string => join(projectsDir(), cwd.replace(/[^A-Za-z0-9]/g, '-'));

/**
 * The session to fold when none is named. Run from inside a Claude Code
 * session (by its shell tool, say), that is the session itself, which Claude
 * Code names in the environment: `current`. Otherwise it is the newest session
 * started in `cwd`. Failing that, the newest one from the nearest folder above
 * it that has any (a project is often opened at its top and worked on from a
 * folder below), named in `above`. Failing that, the newest one on this machine.
 */
export function newestSession(cwd: string): { file: string; here: boolean; above?: string; current?: boolean } | undefined {
  const id = process.env.CLAUDE_CODE_SESSION_ID;
  if (id !== undefined && /^[A-Za-z0-9-]+$/.test(id)) {
    for (const dir of [projectFolder(cwd), ...projectDirs()]) {
      const file = join(dir, `${id}.jsonl`);
      try {
        const st = statSync(file);
        if (st.isFile() && st.size > 0) return { file, here: true, current: true };
      } catch {
        // not in this folder
      }
    }
  }
  for (let dir = cwd; ; ) {
    const own = newest(sessionFiles(projectFolder(dir)));
    if (own !== undefined) return dir === cwd ? { file: own.file, here: true } : { file: own.file, here: false, above: dir };
    const up = dirname(dir);
    if (up === dir) break;
    dir = up;
  }
  const any = newest(projectDirs().flatMap((d) => sessionFiles(d)));
  return any === undefined ? undefined : { file: any.file, here: false };
}

// ---------- the waits ----------

export interface Waits {
  compactions: number;
  waitedMs: number;
  medianMs: number;
  longestMs: number;
  /** Compactions Claude Code had prepared before they were needed. Nobody waited for those. */
  preparedAhead: number;
  sessionFiles: number;
  bytes: number;
  scanMs: number;
}

const MARKER = Buffer.from('"compact_boundary"');

/** Every compaction Claude Code recorded on this machine, with the time it says the model took. */
export function countWaits(): Waits {
  const t0 = performance.now();
  const seen = new Set<string>();
  const took: number[] = [];
  let preparedAhead = 0;
  let sessions = 0;
  let bytes = 0;
  for (const dir of projectDirs()) {
    for (const { file } of sessionFiles(dir)) {
      sessions++;
      bytes += eachLineWith(file, MARKER, (line) => {
        const r = parseLine(line);
        if (r === undefined || !isBoundary(r) || r.isSidechain === true) return;
        const cm = isObj(r.compactMetadata) ? r.compactMetadata : {};
        if (typeof cm.durationMs !== 'number') return;
        // a session resumed from an earlier point repeats its compactions in a new file
        const key = `${String(r.timestamp)}|${cm.durationMs}|${String(cm.preTokens)}`;
        if (seen.has(key)) return;
        seen.add(key);
        if (cm.precomputed === true) preparedAhead++;
        else took.push(cm.durationMs);
      });
    }
  }
  took.sort((x, y) => x - y);
  return {
    compactions: took.length,
    waitedMs: took.reduce((s, x) => s + x, 0),
    medianMs: took.length > 0 ? took[Math.floor(took.length / 2)]! : 0,
    longestMs: took.length > 0 ? took[took.length - 1]! : 0,
    preparedAhead,
    sessionFiles: sessions,
    bytes,
    scanMs: performance.now() - t0,
  };
}
