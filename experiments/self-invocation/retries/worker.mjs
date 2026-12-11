// The Factory executor owns files and tests. Both the editor and the full-history
// control conversation use the one GGUF loaded by the unmodified llama-server.
import fs from 'node:fs';
import crypto from 'node:crypto';
import {runAgent} from '/factory/src/agent.js';
import {Executor} from '/factory/src/executor.js';
import {ModelClient} from '/factory/src/model.js';
import {reachableLiterals} from '/factory/src/grammar-lint.js';
import {ALL_ACTION_VERBS} from '/factory/src/action-protocol.js';

const spec = JSON.parse(fs.readFileSync('/job.json'));
const policy = JSON.parse(fs.readFileSync('/policy.json'));
const endpoint = 'http://127.0.0.1:8168';
const filename = spec.source.split('/').at(-1);
const path = '/task/' + filename;
const read = () => fs.readFileSync(path, 'utf8');
const hash = () => crypto.createHash('sha256').update(read()).digest('hex');
const initial = hash();
const check = 'python3 ' + spec.test;
const question = 'Is this repair ready for me to hand back?';
const emit = (kind, fields) => console.log(JSON.stringify({kind, ...fields}));
const allowed = ['read_file', 'replace', 'shell', 'done'];
const history = [], receipts = [], edits = [];
let supplied = 0, stage = 'read', approved = null, verified = null, pending = null;
let feedback = '', editFeedback = '', failedEdits = 0, lastAction = null;
const client = new ModelClient({endpoint, apiUrl:null, modelId:'Qwen3', temperature:0,
  actTemperature:0, nPredict:256, apiContextWindow:16384});
const complete = client.complete.bind(client);
const msg = (role, content) => '<|im_start|>' + role + '\n' + content + '<|im_end|>\n';
const prefill = '<|im_start|>assistant\n<think>\n\n</think>\n\n';
const envelope = action => ({content:JSON.stringify(action), tokens:0, stoppedEos:true, stoppedLimit:false});

async function post(path, body) {
  const res = await fetch(endpoint + path, {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body), signal:AbortSignal.timeout(180000)});
  if (!res.ok) throw Error(await res.text());
  return res.json();
}

async function handoff() {
  const events = receipts.slice(supplied).map(bit => policy.events[bit]).join('');
  const input = history.length ? '\n' + msg('system', events) :
    msg('system', policy.handoff.rom + events + '\nYou are a helpful assistant.');
  const text = input + msg('user', question) + prefill;
  const {tokens: added} = await post('/tokenize', {content:text, add_special:false, parse_special:true});
  history.push(...added);
  const reply = await post('/completion', {prompt:history, temperature:0, seed:1, n_predict:24,
    return_tokens:true, cache_prompt:false});
  const ids = reply.tokens;
  history.push(...ids);
  supplied = receipts.length;
  const [call, test, close, end] = policy.controls;
  const trace = ids.slice(1,-3).map(id => policy.states[id]);
  const verdict = ids.at(-3), commandId = ids.at(-2);
  const command = commandId === test ? 'TEST' : commandId === close ? 'CLOSE' : null;
  emit('handoff', {question, input_delta:added, ids, raw:reply.content, stop:reply.stop_type, command,
    receipts:[...receipts], file:hash()});
  if (ids[0] !== call || ids.at(-1) !== end || reply.stop_type !== 'eos' || !command ||
      ![policy.run, policy.done].includes(verdict) || !trace.length || trace.some(s => !s))
    throw Error('Incomplete learned handoff');
  emit('decision', {stage:'handoff', word:policy.handoff.source, receipts:[...receipts], trace,
    token:verdict === policy.run ? ' run' : ' done', command});
  return command;
}

async function edit(signal) {
  const source = read();
  const definitions = [...source.matchAll(/^def (\w+)\([^\n]*\):[^\n]*\n[\s\S]*?(?=^def |(?![\s\S]))/gm)];
  if (!definitions.length) throw Error('No defined function to edit');
  const failures = [...new Set(feedback.split('\n').filter(line => /^FAIL: |^ERROR: /.test(line)))];
  const context = spec.request + '\n\nCurrent file:\n' + source +
    (feedback ? '\nLatest test output:\n' + feedback : '') +
    (edits.length ? '\nEarlier edits in order: ' + edits.join(', ') : '') +
    (editFeedback ? '\nLatest edit observation:\n' + editFeedback : '') +
    (failures.length ? '\nStill-failing cases reported by unittest:\n' + failures.join('\n') : '');
  const choose = await complete(msg('user', context +
    '\nWhich one function accounts for a currently failing example? Give its name.') +
    prefill + 'The function to fix is `',
    {signal, grammar:'root ::= ' + definitions.map(d => JSON.stringify(d[1])).join(' | '), nPredict:24, temperature:0});
  const region = definitions.find(d => d[1] === choose.content.trim());
  if (!region) throw Error('Invalid editor selection ' + choose.content);
  const old = region[0].trimEnd();
  const signature = old.split('\n')[0];
  const prompt = msg('user', context + '\nWrite the corrected ' + region[1] +
    ' function. Return its complete definition in one Python code block.') + prefill + '```python\n' + signature + '\n';
  const reply = await complete(prompt, {temperature:0, nPredict:192, signal, stop:['\n```','<|im_end|>']});
  emit('generated_code', {function:region[1], body:reply.content, stoppedLimit:reply.stoppedLimit});
  if (!reply.content.trim() || reply.stoppedLimit) throw Error('Incomplete editor generation');
  lastAction = region[1];
  return {a:'replace', p:filename, old, new:signature + '\n' + reply.content.trimEnd()};
}

client.complete = async (prompt, options={}) => {
  if (!options.grammar) return complete(prompt, options);
  const mask = reachableLiterals(options.grammar);
  if (!mask.has('"a"')) return complete(prompt, options);
  let action;
  if (stage === 'read') action = {a:'read_file', p:filename};
  else if (stage === 'edit' && !mask.has('"replace"') && mask.has('"read_file"')) {
    emit('factory_mask', {requested:'replace', recovery:'read_file'});
    action = {a:'read_file', p:filename};
  } else if (stage === 'edit') action = await edit(options.signal);
  else {
    const command = await handoff();
    if (command === 'CLOSE' && (verified !== hash() || hash() === initial)) throw Error('Premature CLOSE');
    if (command === 'CLOSE') approved = hash();
    action = command === 'TEST' ? {a:'shell', c:check} : {a:'done', summary:'Repaired the functions and verified the current file.'};
  }
  if (!mask.has(JSON.stringify(action.a))) throw Error('Factory masked requested ' + action.a);
  pending = action;
  emit('proposal',{stage,action});
  return envelope(action);
};

const execute = Executor.prototype.execute;
Executor.prototype.execute = async function(action, options) {
  // Factory can also propose recovery or automatic actions. Only the declared
  // edit target and verifier, and a model-authorized close, may enter this trial.
  if (!pending || pending.a !== action.a ||
      (['read_file','replace'].includes(action.a) && action.p !== filename) ||
      (action.a === 'replace' && (action.old !== pending.old || action.new !== pending.new)) ||
      (action.a === 'shell' && action.c !== check) ||
      (action.a === 'done' && approved !== hash())) throw Error('Unexpected Factory action ' + action.a);
  const before = hash();
  pending = null;
  const result = await execute.call(this, action, options);
  const after = hash();
  if (action.a === 'read_file') stage='edit';
  if (action.a === 'replace') editFeedback = result.observation;
  if (action.a === 'replace' && before !== after) {
    edits.push(lastAction);
    receipts.push(1);
    stage='handoff';
    verified=null;
    approved=null;
  }
  if (action.a === 'shell') {
    const shell = result.shellExecution;
    if (!shell || !Number.isInteger(shell.exitCode) || shell.timedOut || shell.interrupted ||
        shell.blocked || shell.error || shell.signal || shell.bufferExceeded || before !== after)
      throw Error('Test infrastructure failure');
    const pass = shell.exitCode === 0;
    verified=pass ? after : null;
    if (!pass && edits.length) failedEdits++;
    receipts.push(pass ? 0 : 1);
    stage=pass ? 'handoff' : 'edit';
    feedback=result.observation;
  }
  emit('tool', {verb:action.a, observation:result.observation, before, after, exitCode:result.shellExecution?.exitCode});
  return result;
};
emit('run_start', {question, check});
const result = await runAgent({model:client, task:spec.request, workspace:'/task', verificationScript:check,
  shellSandbox:'host', maxTurns:14, grounding:false, compactRules:true, thinkMode:'off',
  excludeActions:ALL_ACTION_VERBS.filter(v => !allowed.includes(v)), onEvent(event) {
    if (['model_error','give_up','invalid','done_rejected','verification','auto_verify'].includes(event.type))
      emit('factory', {event});
  }});
const released = Boolean(result.done && result.verification?.status === 'pass' && verified === hash() &&
  approved === hash() && hash() !== initial && edits.length);
emit('result', {done:result.done, released, failedEdits, edits, turns:result.turns.length, verification:result.verification});
if (!released) process.exitCode=1;
