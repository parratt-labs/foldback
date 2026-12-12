import type { Msg } from './types.js';

/** One tool call and, when it has arrived, its result. */
export interface CallInfo {
  turn: number;
  msg: number;
  block: number;
  name: string;
  input: unknown;
  /** The call input as JSON text. */
  text: string;
  /** Where the result sits; -1 when there is none yet. */
  rMsg: number;
  rBlock: number;
  rText: string;
  error: boolean;
}

/** A piece of text and where it came from. */
export interface Note {
  msg: number;
  block: number;
  text: string;
}

/**
 * One request from the person and everything the assistant did until the next
 * request. This is the unit the digest is written in.
 */
export interface Turn {
  /** 1-based, in order. Depends only on the messages before it, so it never changes as the chat grows. */
  n: number;
  start: number;
  end: number;
  /** What the person typed: the opening request, then anything typed while the assistant was working. */
  asks: Note[];
  /** The assistant's closing text: what it wrote after its last tool call. */
  answer: Note[];
  /** True when the turn has no closing text and `answer` holds its last working note instead. */
  unfinished: boolean;
  /** Assistant text written between tool calls. */
  notes: Note[];
  calls: CallInfo[];
  /** Images, documents and audio in the turn. */
  media: number;
}

/**
 * Split messages `from` (inclusive) to `to` (exclusive) into turns.
 * `humanText` returns the typed part of a user text block ('' when it is all injected).
 */
export function buildTurns(
  msgs: readonly Msg[],
  from: number,
  to: number,
  humanText: (text: string) => string,
): Turn[] {
  const turns: Turn[] = [];
  let cur: Turn | undefined;
  let texts: Note[] = [];
  let lastCallMsg = -1;
  const pending = new Map<string, CallInfo>();
  const unpaired: CallInfo[] = [];

  const open = (i: number): Turn => ({
    n: turns.length + 1,
    start: i,
    end: i,
    asks: [],
    answer: [],
    unfinished: false,
    notes: [],
    calls: [],
    media: 0,
  });

  const close = (end: number): void => {
    if (cur === undefined) return;
    cur.end = end;
    const closing = texts.filter((t) => t.msg > lastCallMsg);
    if (closing.length > 0) {
      cur.answer = closing;
      cur.notes = texts.filter((t) => t.msg <= lastCallMsg);
    } else if (texts.length > 0) {
      cur.answer = [texts[texts.length - 1]!];
      cur.notes = texts.slice(0, -1);
      cur.unfinished = true;
    }
    turns.push(cur);
    cur = undefined;
    texts = [];
    lastCallMsg = -1;
  };

  const attach = (i: number, bi: number, id: string | undefined, text: string, error: boolean): void => {
    let call = id !== undefined ? pending.get(id) : undefined;
    if (call !== undefined) pending.delete(id!);
    else if (id === undefined) call = unpaired.shift();
    if (call === undefined) return;
    call.rMsg = i;
    call.rBlock = bi;
    call.rText = text;
    call.error = error;
  };

  for (let i = from; i < to; i++) {
    const m = msgs[i]!;
    if (m.role === 'system') continue;
    if (m.role === 'user') {
      const typed: string[] = [];
      let firstText = -1;
      let hasResult = false;
      for (let bi = 0; bi < m.blocks.length; bi++) {
        const b = m.blocks[bi]!;
        if (b.kind === 'text') {
          const h = humanText(b.text);
          if (h.length > 0) {
            typed.push(h);
            if (firstText === -1) firstText = bi;
          }
        } else if (b.kind === 'result') hasResult = true;
      }
      if (typed.length > 0) {
        if (!hasResult) {
          close(i);
          cur = open(i);
        } else if (cur === undefined) cur = open(i);
        cur.asks.push({ msg: i, block: firstText, text: typed.join('\n') });
      }
      for (let bi = 0; bi < m.blocks.length; bi++) {
        const b = m.blocks[bi]!;
        if (b.kind === 'result') attach(i, bi, b.id, b.text, b.error === true);
        else if (b.kind === 'media' && cur !== undefined) cur.media++;
      }
    } else if (m.role === 'tool') {
      for (let bi = 0; bi < m.blocks.length; bi++) {
        const b = m.blocks[bi]!;
        if (b.kind === 'result') attach(i, bi, b.id, b.text, b.error === true);
      }
    } else {
      if (cur === undefined) cur = open(i);
      for (let bi = 0; bi < m.blocks.length; bi++) {
        const b = m.blocks[bi]!;
        if (b.kind === 'text') {
          if (b.text.trim().length > 0) texts.push({ msg: i, block: bi, text: b.text });
        } else if (b.kind === 'call') {
          const call: CallInfo = {
            turn: cur.n,
            msg: i,
            block: bi,
            name: b.name ?? 'tool',
            input: b.input,
            text: b.text,
            rMsg: -1,
            rBlock: -1,
            rText: '',
            error: false,
          };
          cur.calls.push(call);
          if (b.id !== undefined) pending.set(b.id, call);
          else unpaired.push(call);
          lastCallMsg = i;
        } else if (b.kind === 'media') cur.media++;
      }
    }
  }
  close(to);
  return turns;
}
