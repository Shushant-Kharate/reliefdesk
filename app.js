import * as T from './src/triage.js';
import { SEED } from './src/seed.js';

const KEY = 'reliefdesk.v1';
const $ = s => document.querySelector(s);
const state = load();
let model = retrain();

function load() {
  try {
    const s = JSON.parse(localStorage.getItem(KEY) || '{}');
    return {
      cases: (Array.isArray(s.cases) ? s.cases : []).map(T.sanitizeCase).filter(Boolean),
      corrections: (Array.isArray(s.corrections) ? s.corrections : []).filter(c => c && T.CATEGORIES.includes(c.label) && typeof c.text === 'string').slice(-500),
      me: typeof s.me === 'string' ? s.me.slice(0, 80) : '',
    };
  } catch { return { cases: [], corrections: [], me: '' }; }
}
function save() {
  try { localStorage.setItem(KEY, JSON.stringify(state)); }
  catch { flash('#sync-msg', 'Could not save: storage full. Export the case file now.'); }
}
function retrain() { return T.trainNB(SEED.concat(state.corrections)); }
function flash(sel, text) { const el = $(sel); el.textContent = text; clearTimeout(el._t); el._t = setTimeout(() => (el.textContent = ''), 6000); }

// ---- intake ----
function ingest(raw, source) {
  const msgs = /\.csv$/i.test(source || '') ? parseCSV(raw) : T.splitPlain(raw);
  if (!msgs.length) { flash('#intake-msg', 'No messages found.'); return; }
  const r = T.buildCases(model, msgs.slice(0, 5000), state.cases);
  state.cases = r.cases;
  save(); render();
  flash('#intake-msg', `${msgs.length} messages → ${r.added} new cases, ${r.merged} merged as duplicates.`);
}

function parseCSV(raw) {
  const rows = [];
  let row = [], cell = '', q = false;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (q) { if (ch === '"' && raw[i + 1] === '"') { cell += '"'; i++; } else if (ch === '"') q = false; else cell += ch; }
    else if (ch === '"') q = true;
    else if (ch === ',') { row.push(cell); cell = ''; }
    else if (ch === '\n' || ch === '\r') { if (ch === '\r' && raw[i + 1] === '\n') i++; row.push(cell); rows.push(row); row = []; cell = ''; }
    else cell += ch;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  if (!rows.length) return [];
  const head = rows[0].map(h => h.trim().toLowerCase());
  let ti = head.findIndex(h => /^(text|message|msg|request|details|description)$/.test(h));
  const si = head.findIndex(h => /^(sender|name|from)$/.test(h));
  const body = ti >= 0 ? rows.slice(1) : rows;
  if (ti < 0) ti = 0;
  return body.map(r => ({ text: (r[ti] || '').trim(), sender: si >= 0 ? (r[si] || '').trim() : '', date: '', time: '' })).filter(m => m.text.length > 3);
}

$('#btn-triage').onclick = () => { ingest($('#input').value); $('#input').value = ''; };
$('#file').onchange = async e => { const f = e.target.files[0]; if (f) ingest(await f.text(), f.name); e.target.value = ''; };
$('#btn-sample').onclick = async () => {
  try { const r = await fetch('sample/demo-chat.txt'); ingest(await r.text(), 'demo.txt'); }
  catch { flash('#intake-msg', 'Demo file not available offline yet. Open the app once online.'); }
};

// ---- queue ----
const catSel = $('#f-cat');
for (const c of T.CATEGORIES) catSel.add(new Option(T.CATEGORY_LABELS[c], c));
for (const id of ['#q', '#f-cat', '#f-status', '#f-level']) $(id).addEventListener('input', render);
$('#seed-n').textContent = SEED.length;
$('#me').value = state.me;
$('#me').oninput = e => { state.me = e.target.value.trim(); save(); };

function visible() {
  const q = $('#q').value.trim().toLowerCase();
  const cat = $('#f-cat').value, st = $('#f-status').value, lv = $('#f-level').value;
  return T.sortCases(state.cases).filter(c =>
    (!cat || c.label === cat) &&
    (!st || (st === 'open' ? c.status !== 'resolved' : c.status === st)) &&
    (!lv || (lv === 'critical' ? c.level === 'critical' : c.level === 'critical' || c.level === 'high')) &&
    (!q || [c.text, c.sender, c.notes, c.assignee, ...c.phones, ...c.location, ...c.reports.map(r => r.text)].join(' ').toLowerCase().includes(q)));
}

function render() {
  const list = $('#list');
  list.textContent = '';
  const tpl = $('#case-tpl');
  const items = visible();
  for (const c of items) list.append(renderCase(tpl, c));
  $('#empty').hidden = items.length > 0;
  $('#empty').textContent = state.cases.length ? 'No cases match these filters.' : 'No cases yet. Paste messages above or load the demo chat.';
  const open = state.cases.filter(c => c.status !== 'resolved');
  const stats = $('#stats');
  stats.textContent = '';
  const add = (t, cls) => { const s = document.createElement('span'); s.textContent = t; if (cls) s.className = cls; stats.append(s); };
  add(`${open.filter(c => c.level === 'critical').length} critical`, 'c');
  add(`${open.length} open`);
  add(`${state.cases.filter(c => c.status === 'resolved').length} resolved`);
  add(`${state.cases.reduce((n, c) => n + c.reports.length, 0)} reports`);
}

function renderCase(tpl, c) {
  const el = tpl.content.firstElementChild.cloneNode(true);
  el.classList.add(c.level);
  if (c.status === 'resolved') el.classList.add('resolved');
  el.querySelector('.num').textContent = c.urgency;
  el.querySelector('.lvl').textContent = c.level;
  const sel = el.querySelector('.cat');
  for (const k of T.CATEGORIES) sel.add(new Option(T.CATEGORY_LABELS[k], k));
  sel.value = c.label;
  sel.onchange = () => correct(c, sel.value);
  const conf = el.querySelector('.conf');
  if (c.corrected) conf.textContent = 'set by volunteer';
  else if (c.lowConfidence) { conf.textContent = `unsure (${Math.round(c.confidence * 100)}%), please check`; conf.className = 'conf unsure'; }
  else conf.textContent = `model ${Math.min(99, Math.round(c.confidence * 100))}% sure`;
  el.querySelector('.reports').textContent = c.reports.length > 1 ? `${c.reports.length} reports merged` : '';
  el.querySelector('.who').textContent = [c.sender, c.date, c.time].filter(Boolean).join(' · ');
  el.querySelector('.text').textContent = c.text;
  const chips = el.querySelector('.chips');
  for (const r of c.reasons) {
    const s = document.createElement('span');
    s.className = /offer|safe|forwarded/.test(r) ? 'chip neg' : 'chip';
    s.textContent = r;
    chips.append(s);
  }
  const facts = el.querySelector('.facts');
  if (c.people) facts.append(fact(`👥 ${c.people} people`));
  for (const p of c.phones) { const a = document.createElement('a'); a.href = 'tel:' + p; a.textContent = '📞 ' + p; facts.append(a); }
  for (const l of c.location) facts.append(fact('📍 ' + l));
  if (c.assignee) facts.append(fact('🙋 ' + c.assignee));
  const all = el.querySelector('.all');
  for (const r of c.reports) { const li = document.createElement('li'); li.textContent = [r.sender, r.time].filter(Boolean).join(' ') + (r.sender || r.time ? ': ' : '') + r.text; all.append(li); }
  const notes = el.querySelector('.notes');
  notes.value = c.notes || '';
  notes.onchange = () => update(c, { notes: notes.value });
  const st = el.querySelector('.status');
  st.value = c.status;
  st.onchange = () => update(c, { status: st.value });
  const take = el.querySelector('.take');
  take.onclick = () => {
    if (!state.me) { $('#me').focus(); flash('#sync-msg', 'Type your name first (section 3).'); return; }
    update(c, { assignee: state.me, status: c.status === 'resolved' ? 'resolved' : 'assigned' });
  };
  return el;
}
function fact(t) { const s = document.createElement('span'); s.textContent = t; return s; }

function update(c, patch) {
  Object.assign(c, patch, { updated: Date.now() });
  save(); render();
}

function correct(c, label) {
  state.corrections.push({ label, text: c.text });
  if (state.corrections.length > 500) state.corrections.splice(0, state.corrections.length - 500);
  model = retrain();
  const a = T.scoreUrgency(c.text, label);
  update(c, { label, corrected: true, lowConfidence: false, urgency: Math.max(a.score, c.reports.length > 1 ? c.urgency : 0), level: a.level, reasons: a.reasons });
  flash('#intake-msg', 'Thanks. The model on this device learned from your correction.');
}

// ---- sync ----
function download(name, text, type) {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = document.createElement('a'); a.href = url; a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const stamp = () => new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');
$('#btn-export').onclick = () => {
  download(`reliefdesk-cases-${stamp()}.json`, JSON.stringify({ app: 'reliefdesk', v: 1, exported: Date.now(), by: state.me, cases: state.cases }, null, 1), 'application/json');
  flash('#sync-msg', `Exported ${state.cases.length} cases.`);
};
$('#btn-csv').onclick = () => download(`reliefdesk-${stamp()}.csv`, '﻿' + T.toCSV(T.sortCases(state.cases)), 'text/csv');
$('#import').onchange = async e => {
  const f = e.target.files[0]; e.target.value = '';
  if (!f) return;
  try {
    const data = JSON.parse(await f.text());
    if (data.app !== 'reliefdesk' || !Array.isArray(data.cases)) throw new Error('not a ReliefDesk file');
    const clean = data.cases.map(T.sanitizeCase).filter(Boolean);
    const skipped = data.cases.length - clean.length;
    const r = T.mergeCaseFiles(state.cases, clean);
    state.cases = r.cases; save(); render();
    flash('#sync-msg', `Imported: ${r.added} new, ${r.updated} updated${skipped ? `, ${skipped} broken entries skipped` : ''}${typeof data.by === 'string' && data.by ? ' from ' + data.by.slice(0, 80) : ''}.`);
  } catch (err) { flash('#sync-msg', 'Could not import: ' + err.message); }
};
$('#btn-clear').onclick = () => {
  if (!confirm('Delete all cases on this device? Export first if you need them.')) return;
  state.cases = []; save(); render();
};

// ---- offline ----
function net() { const el = $('#net'); el.textContent = navigator.onLine ? 'online' : 'offline – still working'; el.classList.toggle('off', !navigator.onLine); }
addEventListener('online', net); addEventListener('offline', net); net();
if ('serviceWorker' in navigator && location.protocol !== 'file:') navigator.serviceWorker.register('sw.js').catch(() => {});

render();
// ?demo=1 loads the synthetic demo chat once, so judges see a full queue in one click.
if (new URLSearchParams(location.search).has('demo') && !state.cases.length) $('#btn-sample').click();
