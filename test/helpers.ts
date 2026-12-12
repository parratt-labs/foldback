/** Deterministic synthetic conversations for the tests: tool-heavy, with files, commands, errors and a web address. */

type Obj = Record<string, unknown>;

const filler = (seed: number, lines: number): string => {
  const out: string[] = [];
  for (let i = 0; i < lines; i++) out.push(`  const value_${seed}_${i} = compute_step(${seed}, ${i}); // line ${i} of module ${seed}`);
  return out.join('\n');
};

/** `turns` requests in Anthropic Messages format. Each turn reads a file, runs a command (every third one fails), edits the file and answers. */
export function anthropicChat(turns: number, system = true): Obj[] {
  const msgs: Obj[] = [];
  if (system) msgs.push({ role: 'system', content: 'You are a coding agent.' });
  for (let i = 1; i <= turns; i++) {
    const path = `/work/app/src/mod_${i}.ts`;
    msgs.push({ role: 'user', content: `Request ${i}: please make handler_${i} in mod_${i}.ts validate its input and keep the tests green.` });
    msgs.push({
      role: 'assistant',
      content: [
        { type: 'text', text: `Reading mod_${i}.ts first to see how handler_${i} is built.` },
        { type: 'tool_use', id: `tu_${i}_1`, name: 'Read', input: { file_path: path } },
      ],
    });
    msgs.push({ role: 'user', content: [{ type: 'tool_result', tool_use_id: `tu_${i}_1`, content: `export function handler_${i}(input) {\n${filler(i, 40)}\n}` }] });
    msgs.push({
      role: 'assistant',
      content: [{ type: 'tool_use', id: `tu_${i}_2`, name: 'Bash', input: { command: `cd /work/app && npm test -- mod_${i}` } }],
    });
    const failed = i % 3 === 0;
    msgs.push({
      role: 'user',
      content: [
        {
          type: 'tool_result',
          tool_use_id: `tu_${i}_2`,
          is_error: failed,
          content: failed ? `FAIL src/mod_${i}.test.ts\nError: expected handler_${i} to reject empty input (case ${i})\n${filler(i, 20)}` : `PASS src/mod_${i}.test.ts\n${filler(i, 20)}`,
        },
      ],
    });
    msgs.push({
      role: 'assistant',
      content: [
        { type: 'text', text: failed ? `The test for handler_${i} fails on empty input, fixing the guard.` : `Tests pass, adding the validation now.` },
        {
          type: 'tool_use',
          id: `tu_${i}_3`,
          name: 'Edit',
          input: { file_path: path, old_string: `handler_${i}(input) {`, new_string: `handler_${i}(input) {\n  if (!input) throw new ValidationError_${i}('empty');\n  function checkShape_${i}() {}` },
        },
      ],
    });
    msgs.push({ role: 'user', content: [{ type: 'tool_result', tool_use_id: `tu_${i}_3`, content: 'File updated.' }] });
    if (i % 5 === 0) {
      msgs.push({
        role: 'assistant',
        content: [{ type: 'tool_use', id: `tu_${i}_4`, name: 'WebFetch', input: { url: `https://docs.example.com/guide/validation-${i}?ref=agent`, prompt: 'How should empty input be rejected?' } }],
      });
      msgs.push({ role: 'user', content: [{ type: 'tool_result', tool_use_id: `tu_${i}_4`, content: `Guide ${i}: reject empty input with a typed error. secret-marker-${i}` }] });
    }
    msgs.push({ role: 'assistant', content: [{ type: 'text', text: `Done with module ${i}: handler_${i} now rejects empty input with ValidationError_${i}, and the tests for mod_${i}.ts pass.` }] });
  }
  return msgs;
}

/** The same conversation in OpenAI Chat Completions format. */
export function openaiChat(turns: number): Obj[] {
  const msgs: Obj[] = [{ role: 'system', content: 'You are a coding agent.' }];
  const call = (id: string, name: string, args: Obj): Obj => ({ id, type: 'function', function: { name, arguments: JSON.stringify(args) } });
  for (let i = 1; i <= turns; i++) {
    const path = `/work/app/src/mod_${i}.ts`;
    msgs.push({ role: 'user', content: `Request ${i}: please make handler_${i} in mod_${i}.ts validate its input and keep the tests green.` });
    msgs.push({ role: 'assistant', content: `Reading mod_${i}.ts first.`, tool_calls: [call(`c_${i}_1`, 'read_file', { path })] });
    msgs.push({ role: 'tool', tool_call_id: `c_${i}_1`, content: `export function handler_${i}(input) {\n${filler(i, 40)}\n}` });
    msgs.push({ role: 'assistant', content: null, tool_calls: [call(`c_${i}_2`, 'run_shell', { command: `cd /work/app && npm test -- mod_${i}` })] });
    msgs.push({ role: 'tool', tool_call_id: `c_${i}_2`, content: i % 3 === 0 ? `Error: expected handler_${i} to reject empty input\nexit code 1` : `PASS src/mod_${i}.test.ts\n${filler(i, 20)}` });
    msgs.push({ role: 'assistant', content: null, tool_calls: [call(`c_${i}_3`, 'edit_file', { path, new_str: `function checkShape_${i}() {}` })] });
    msgs.push({ role: 'tool', tool_call_id: `c_${i}_3`, content: 'File updated.' });
    msgs.push({ role: 'assistant', content: `Done with module ${i}: handler_${i} now rejects empty input.` });
  }
  return msgs;
}
