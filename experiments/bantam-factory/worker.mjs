import assert from 'node:assert/strict';
import fs from 'node:fs';
import crypto from 'node:crypto';
import {execFileSync} from 'node:child_process';
import { runAgent } from '/factory/src/agent.js';
import { Executor } from '/factory/src/executor.js';
import { ACTION_VERBS, actionGrammar } from '/factory/src/grammar.js';
import { reachableLiterals } from '/factory/src/grammar-lint.js';
import { ModelClient } from '/factory/src/model.js';
import { ALL_ACTION_VERBS } from '/factory/src/action-protocol.js';

const endpoint = 'http://127.0.0.1:8168';
const spec = JSON.parse(fs.readFileSync('/job.json', 'utf8'));
const filename = spec.source.split('/').at(-1);
const target = '/task/' + filename;
const check = 'python3 ' + spec.test;
const task = spec.request + ' Read ' + filename + ', make the change, run ' + check + ', and finish.';
const policy = JSON.parse(fs.readFileSync('/policy.json'));
const record = (kind, data) => console.log(JSON.stringify({ kind, ...data }));
const hash = () => crypto.createHash('sha256').update(fs.readFileSync(target)).digest('hex');
const initial = hash();
let lastObserved = initial;
const originalSource = fs.readFileSync(target, 'utf8').trimEnd();
// A declared existing function is the edit span. Python determines its exact extent
// from the starting source without importing or executing the module.
function locateFunction(signature) {
  if (!signature) return null;
  const scan = [
    'import ast, json, sys',
    'lines = sys.stdin.read().splitlines(keepends=True)',
    'declared = ast.parse(sys.argv[1] + "\\n    pass").body',
    'assert len(declared) == 1 and isinstance(declared[0], ast.FunctionDef)',
    'matches = [n for n in ast.parse("".join(lines)).body if isinstance(n, ast.FunctionDef) and n.name == declared[0].name]',
    'assert len(matches) <= 1',
    'print(json.dumps([matches[0].lineno-1, matches[0].end_lineno] if matches else None))',
  ].join('\n');
  const span = JSON.parse(execFileSync('python3', ['-I', '-c', scan, signature], {input: originalSource}));
  if (!span) return null;
  const lines = originalSource.split('\n');
  return {prefix: lines.slice(0, span[0]).join('\n') + (span[0] ? '\n' : ''),
    source: lines.slice(...span).join('\n'),
    suffix: span[1] < lines.length ? '\n' + lines.slice(span[1]).join('\n') : ''};
}
const region = locateFunction(spec.signature);
const reads = [0], checks = [0];
const receiptTags = ['reset', 'read', 'edit', 'test'];
let receiptTag = 'reset';
let latestToolOutput = '';

// Consecutive receipts are supplied in time order. The VM attends to the newest event,
// executes the supplied word and halts. These completions use greedy sampling without a grammar.
async function decode(stage, word, receipts) {
  const prompt = word.rom + receipts.map(bit => policy.events[bit]).join('') + 'Action';
  const response = await fetch(endpoint + '/completion', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({prompt, temperature: 0, n_predict: word.length, return_tokens: true, cache_prompt: false}),
    signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) throw Error(await response.text());
  const { tokens } = await response.json();
  const trace = tokens.slice(0, -1).map(id => policy.states[id]);
  const last = tokens.at(-1);
  if (trace.length !== word.length - 1 || trace.some(state => !state) ||
      trace[0] !== '<|fiw:s0:_|>' || ![policy.run, policy.done].includes(last)) {
    throw Error('invalid Forth decode: ' + JSON.stringify(tokens));
  }
  const allow = last === policy.run;
  record('decision', {stage, receipts: [...receipts], word: word.source, trace,
    token: allow ? ' run' : ' done'});
  return {trace, allow};
}

async function decide(stage, receipts, operand) {
  return (await decode(stage, policy.guards[Number(operand)], receipts)).allow;
}

async function route(tag, receipts) {
  const word = policy.routes[receiptTags.indexOf(tag)];
  const {trace} = await decode('route after ' + tag, word, receipts);
  const match = /^<\|fiw:s6:([01]{2})\|>$/.exec(trace[6]);
  if (!match) throw Error('missing Forth dispatch value');
  return ['read_file', 'replace', 'shell', 'done'][parseInt(match[1], 2)];
}

function observeFile() {
  const digest = hash();
  if (digest !== lastObserved) {
    checks.push(0);
    receiptTag = 'edit';
    lastObserved = digest;
  }
  return digest;
}

const verbs = new Set(['read_file', 'list_dir', 'replace', 'shell', 'done']);
const execute = Executor.prototype.execute;
Executor.prototype.execute = async function(action, options) {
  const before = observeFile();
  record('proposal', {action});
  const refuse = reason => {
    latestToolOutput = reason;
    record('refusal', {verb: action.a, reason});
    return {observation: 'Forth controller: ' + reason};
  };
  if (!verbs.has(action.a)) return refuse('unsupported operation in this single-file trial.');
  if (action.a === 'replace' && !(await decide('edit', reads, action.p === filename))) {
    return refuse('read ' + filename + ' before editing it. This task has one editable file.');
  }
  if (action.a === 'shell' && action.c.trim() !== check) return refuse('run the configured test command: ' + check);
  if (action.a === 'done' && !(await decide('finish', checks, before !== initial))) {
    return refuse('finish needs an actual change and passing tests for the latest edit. Run ' + check);
  }
  const result = await execute.call(this, action, options);
  if (action.a === 'read_file' && action.p === filename && result.observation.startsWith(filename + ' (')) {
    reads.push(1); receiptTag = 'read';
  }
  const after = observeFile();
  if (action.a === 'shell') {
    const execution = result.shellExecution;
    const passed = execution?.exitCode === 0 && !execution.timedOut && !execution.interrupted &&
      !execution.blocked && !execution.bufferExceeded && !execution.error && !execution.signal && before === after;
    checks.push(Number(passed));
    receiptTag = 'test';
  }
  latestToolOutput = result.observation;
  record('tool', {verb: action.a, observation: result.observation, before, after, exitCode: result.shellExecution?.exitCode});
  return result;
};

const model = new ModelClient({endpoint, apiUrl: null, modelId: 'Qwen3', temperature: 0,
  actTemperature: 0, nPredict: 384, apiContextWindow: 16384});
// Guide the next action before sampling. Factory's own active mask is always respected.
const complete = model.complete.bind(model);
model.complete = async (prompt, options = {}) => {
  if (process.env.FIW_ROUTING === 'veto' || !options.grammar) return complete(prompt, options);
  const available = reachableLiterals(options.grammar);
  if (!available.has('"a"')) return complete(prompt, options);
  observeFile();
  const next = await route(receiptTag, checks);
  if (!available.has(JSON.stringify(next))) {
    record('factory_mask', {requested: next, available: [...verbs].filter(verb => available.has(JSON.stringify(verb)))});
    return complete(prompt, options);
  }
  const grammar = actionGrammar({excludeVerbs: ACTION_VERBS.filter(verb => verb !== next)});
  record('route', {next});
  if (next === 'replace' && spec.signature && process.env.FIW_EDIT_MODE !== 'native') {
    // The model writes Python. Bind those bytes to the exact original function
    // span, or to the appended definition when the task adds a new one.
    const current = fs.readFileSync(target, 'utf8').trimEnd();
    const anchor = originalSource.split('\n').at(-1);
    const prefix = region?.prefix ?? originalSource;
    const suffix = region?.suffix ?? '';
    if (!current.startsWith(prefix) || !current.endsWith(suffix)) throw Error('unexpected change outside the requested function');
    const body = current.slice(prefix.length, current.length - suffix.length);
    const old = region ? body : anchor + body;
    const {open, close} = model.template;
    const instruction = spec.request + (region ? '\nOriginal function:\n' + region.source : '') +
      '\nWrite only the requested Python function in one fenced code block.' +
      (current !== originalSource ? '\nPrevious attempt:\n' + body +
        '\nTest feedback:\n' + latestToolOutput.slice(-1800) : '');
    const signature = spec.signature;
    let bodyPrompt = open('user') + instruction + close + model.assistantPrefill;
    if (current !== originalSource) {
      const reasoningPrompt = open('user') + instruction +
        '\nReason about what the test expected versus what the previous function returned.' +
        close + open('assistant') + '<think>\n';
      const analysis = await complete(reasoningPrompt, {temperature: 0, nPredict: 800,
        stop: ['</think>', '<|im_end|>'], signal: options.signal});
      record('repair_reasoning', {tokens: analysis.tokens});
      bodyPrompt = reasoningPrompt + analysis.content + '\n</think>\n\n';
    }
    const codePrompt = bodyPrompt + '```python\n' + signature + '\n';
    const out = await complete(codePrompt, {temperature: 0, nPredict: 256, stop: ['\n```', '<|im_end|>'], signal: options.signal});
    if (out.stoppedLimit || !out.content.trim()) throw Error('incomplete function body');
    const source = signature + '\n' + out.content.trimEnd();
    record('generated_code', {source});
    return {...out, content: JSON.stringify({a: 'replace', p: filename, old, new: region ? source : anchor + '\n\n\n' + source})};
  }
  if (next === 'replace' && !spec.signature && process.env.FIW_EDIT_MODE !== 'native') {
    const {open, close} = model.template;
    const current = fs.readFileSync(target, 'utf8');
    const message = spec.request + '\n\nSource of ' + filename + ':\n' + current +
      '\nTool feedback:\n' + latestToolOutput.slice(-1600) +
      '\nReturn one exact-match replace JSON object. Use p=' + JSON.stringify(filename) +
      '. In old, quote the existing lines you are changing exactly; in new, write the corrected Python lines.';
    prompt = open('user') + message + close + model.assistantPrefill;
  }
  return complete(prompt, {...options, grammar});
};
// Exercise both verdicts with transient receipt histories. The live workspace starts at reset.
for (const flag of [0, 1]) {
  const receipts = [flag, 1 - flag, flag];
  for (const [tag, expected] of [['reset', 'read_file'], ['read', 'replace'], ['edit', 'shell'],
      ['test', flag ? 'done' : 'replace']]) {
    assert.equal(await route(tag, receipts), expected);
  }
  for (const operand of [0, 1]) {
    assert.equal(await decide('guard probe', receipts, operand), Boolean(flag && operand));
  }
}
record('preflight', {passed: 12});
const supportingContext = process.env.FIW_EDIT_MODE === 'native' && spec.signature && !region
  ? 'The deliverable is a new top-level definition with this signature: ' + spec.signature +
    ' Keep the existing definitions intact. To add code with replace, use an existing source line as the old anchor. ' +
    'Set new to the anchor plus the complete new definition. The read_file action supplies the exact source text.'
  : '';
const result = await runAgent({model, task, supportingContext, workspace: '/task', verificationScript: check, shellSandbox: 'host',
  maxTurns: 12, grounding: false, compactRules: true, thinkMode: 'off',
  excludeActions: ALL_ACTION_VERBS.filter(verb => !verbs.has(verb)),
  onEvent(event) {
    if (['model_error','give_up','action','invalid','done_rejected','verification','auto_verify'].includes(event.type))
      record('factory', {event});
  },
});
// Factory can also close at its turn limit. Apply the same policy to every exported finish.
const released = await decide('release', checks, observeFile() !== initial);
record('result', {done: result.done, modelFailure: result.modelFailure, summary: result.summary, turns: result.turns.length,
  verification: result.verification, released});
if (!(released && result.done && result.verification?.status === 'pass')) process.exitCode = 1;
