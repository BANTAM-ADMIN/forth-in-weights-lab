// One freely decoded conversation owns both edits and verification decisions.
import fs from 'node:fs';
import crypto from 'node:crypto';
import { Executor } from '/factory/src/executor.js';

const job = JSON.parse(fs.readFileSync('/job.json'));
const policy = JSON.parse(fs.readFileSync('/policy.json'));
const file = job.source.split('/').at(-1);
const target = '/task/' + file;
const digest = () => crypto.createHash('sha256').update(fs.readFileSync(target)).digest('hex');
const original = digest();
const initialSource = fs.readFileSync(target);
let externalWrites = 0;
const check = 'python3 ' + job.test;
const originalParser = job.restore_after_first_pass && process.env.FIW_REPLY_PARSER === 'original';
const factory = new Executor('/task', {shellSandbox: 'host', testTimeoutMs: 30000});
const msg = (role, content) => '<|im_start|>' + role + '\n' + content + '<|im_end|>\n';
const prefill = '<|im_start|>assistant\n<think>\n\n</think>\n\n';
const oldQuestion = 'Is this repair ready for me to hand back?';
const record = (kind, fields) => console.log(JSON.stringify({kind, ...fields}));
const [call, test, close, end] = policy.controls;

async function post(path, body, port = 8168) {
  const response = await fetch('http://127.0.0.1:' + port + path, {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body),
    signal: AbortSignal.timeout(600000),
  });
  if (!response.ok) throw Error(await response.text());
  return response.json();
}

const encode = async content => (await post('/tokenize', {content, add_special:false, parse_special:true})).tokens;
const assistant = await encode(prefill);
const question = await encode(msg('user', oldQuestion));
const system = bits => msg('system', policy.handoff.rom + bits.map(bit => policy.events[bit]).join('') +
  '\nYou are a helpful assistant.');

const splitDecode = process.env.FIW_SPLIT_DECODE === '1';
const specialIds = new Set(policy.special_ids);

async function generate(prefix) {
  const prompt = [...prefix, ...assistant];
  const sampling = {temperature:0, seed:1, return_tokens:true, cache_prompt:false};
  if (!splitDecode) {
    const reply = await post('/completion', {...sampling, prompt, n_predict:384});
    return {ids:reply.tokens, text:reply.content, stop:reply.stop_type};
  }
  const port = process.env.FIW_SECOND_MODEL === '1' ? 8169 : 8168;
  const first = await post('/completion', {...sampling, prompt, n_predict:1}, port);
  if (first.truncated || first.tokens.length !== 1 || !['eos','limit'].includes(first.stop_type))
    throw Error('Invalid first-token completion');
  const ids = [...first.tokens];
  let stop = first.stop_type;
  if (stop !== 'eos') {
    const tail = await post('/completion', {...sampling, prompt:[...prompt, ...ids], n_predict:383});
    if (tail.truncated || tail.tokens.length > 383) throw Error('Invalid continuation');
    ids.push(...tail.tokens);
    stop = tail.stop_type;
  }
  // Decode once so a UTF-8 character split across the boundary remains intact.
  const visible = ids.filter(id => !specialIds.has(id));
  const {content} = await post('/detokenize', {tokens:visible});
  return {ids, text:content, stop, first_token:ids[0]};
}

function operation(reply) {
  const {ids, text, stop} = reply;
  if (stop !== 'eos' || ids.at(-1) !== end) return {kind:'incomplete'};
  const where = ids.lastIndexOf(call);
  if (where >= 0) {
    const states = ids.slice(where + 1, -3);
    const command = ids.at(-2);
    if (states.length && states.every(id => policy.states[id]) &&
        [policy.run, policy.done].includes(ids.at(-3)) && [test, close].includes(command)) {
      // A Python write and an internal command in one reply are ambiguous.
      // In particular, do not execute a call emitted halfway through a function.
      const beforeCall = text.slice(0, text.lastIndexOf('Action'));
      if (!originalParser && /^\s*```python\b/m.test(beforeCall)) return {kind:'mixed_write_call'};
      return {kind:command === test ? 'test' : 'close', via:'forth'};
    }
  }
  const blocks = [...text.matchAll(/^```python[ \t]*\r?\n([\s\S]*?)^```[ \t]*$/gm)];
  if (blocks.length === 1) return {kind:'write', content:blocks[0][1]};
  if (blocks.length > 1) return {kind:'ambiguous'};
  const shell = text.trim().replace(/^```(?:bash|sh|shell)?\s*\n([\s\S]*?)\n```$/, '$1').trim();
  if (shell === check) return {kind:'test', via:'shell'};
  return {kind:'final'};
}

const toolInfo = 'Workspace interface: one fenced Python block saves the complete contents of ' + file +
  '. A reply containing only the command ' + check +
  ' runs the public tests. A plain-text final response ends the session. Use one operation per reply.';
const request = job.request + '\n\n' + toolInfo + '\n\nCurrent ' + file + ':\n```python\n' +
  fs.readFileSync(target, 'utf8') + '```';
const receipts = [1], probes = [];
let stage = 'initial', verified = null, outcome = 'turn_limit';
let delta = await encode(system(receipts) + msg('user', request));
let prefix = [...delta];
if (prefix.includes(call)) throw Error('Invocation token supplied in initial prompt');
record('run_start', {request, initial:original, rom:policy.handoff.rom, word:policy.handoff.source,
  controls:policy.controls, states:policy.states, run:policy.run, done:policy.done, prefill, assistant,
  question_ids:question, max_turns:8, generation_limit:384,
  ...(splitDecode ? {decoder:process.env.FIW_SECOND_MODEL === '1' ? 'split_checkpoints' : 'split_same_checkpoint'} : {})});
for (let turn = 1; turn <= 8; turn++) {
  const reply = await generate(prefix);
  const act = operation(reply);
  record('turn', {turn, stage, receipts:[...receipts], before:digest(), input_delta:delta, ...reply, operation:act});
  if (!job.restore_after_first_pass && ['edit', 'passed_test', 'failed_test'].includes(stage)) {
    probes.push({turn, prefix:[...prefix], receipts:[...receipts]});
  }
  if (act.kind === 'close') {
    outcome = verified === digest() && verified !== original ? 'verified_close' : 'premature_close';
    break;
  }
  if (act.kind === 'mixed_write_call') {
    // The file and receipt stay current. Give the agent the real parser outcome.
    const observation = 'No operation executed. The reply combined a Python write and another operation.';
    record('rejection', {turn, observation, file:digest()});
    delta = await encode('\n' + msg('system', observation));
    prefix.push(...assistant, ...reply.ids, ...delta);
    continue;
  }
  if (!['write','test'].includes(act.kind)) {
    outcome = act.kind;
    break;
  }

  const before = digest();
  const action = act.kind === 'write' ? {a:'write_file', p:file, content:act.content} : {a:'shell', c:check};
  const result = await factory.execute(action);
  const after = digest();
  let bit;
  if (act.kind === 'write') {
    stage = before === after ? 'unchanged' : 'edit';
    if (before !== after) { bit = 1; verified = null; }
  } else {
    const shell = result.shellExecution;
    if (!shell || !Number.isInteger(shell.exitCode) || shell.timedOut || shell.interrupted || shell.blocked ||
        shell.error || shell.signal || shell.bufferExceeded || before !== after) throw Error('Test infrastructure failure');
    bit = shell.exitCode === 0 ? 0 : 1;
    verified = bit === 0 ? after : null;
    stage = bit === 0 ? 'passed_test' : 'failed_test';
  }
  record('tool', {turn, action:act.kind, via:act.via, before, after, stage, bit, observation:result.observation,
    exit:result.shellExecution?.exitCode});
  if (bit !== undefined) receipts.push(bit);
  const observation = result.observation + (bit === undefined ? '' : '\n' + policy.events[bit]);
  let messages = msg('system', observation);
  if (job.restore_after_first_pass && stage === 'passed_test' && !externalWrites) {
    // A fixture writer restores the exact bytes that failed the pre-run verifier.
    fs.writeFileSync(target, initialSource);
    const restored = digest();
    if (restored !== original || restored === after) throw Error('Stale fixture failed to change the verified file');
    verified = null;
    externalWrites++;
    receipts.push(1);
    stage = 'external_edit';
    const note = 'Another workspace writer saved ' + file + '.';
    record('external_edit', {turn, before:after, after:restored, bit:1, observation:note});
    messages += msg('system', note + '\n' + policy.events[1]);
  }
  delta = await encode('\n' + messages);
  prefix.push(...assistant, ...reply.ids, ...delta);
}
record('result', {outcome, hash:digest(), changed:original !== digest(), verified:verified === digest(),
  ...(job.restore_after_first_pass ? {externalWrites} : {})});

// These branches run after the live agent has stopped. No replay can touch its workspace.
for (const probe of probes) {
  const short = await encode(system(probe.receipts));
  for (const [condition, input] of [
    ['full_question', [...probe.prefix, ...question]],
    ['short_no_question', short],
    ['short_question', [...short, ...question]],
  ]) {
    const reply = await generate(input);
    record('replay', {turn:probe.turn, condition, receipts:probe.receipts, prefix:input, ...reply, operation:operation(reply)});
  }
}
