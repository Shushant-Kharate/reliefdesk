import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../src/triage.js';
import { SEED } from '../src/seed.js';
import { HOLDOUT } from './holdout.mjs';

const model = T.trainNB(SEED);

test('tokenize maps Hinglish/Hindi synonyms to shared tokens', () => {
  assert.deepEqual(T.tokenize('Paani chahiye'), ['water', 'chahiye']);
  assert.ok(T.tokenize('बच्चे भूखे').includes('child'));
});

test('held-out messages (not in seed) are classified mostly right', () => {
  let ok = 0;
  const wrong = [];
  for (const [label, text] of HOLDOUT) {
    const got = T.analyze(model, { text }).label;
    if (got === label) ok++; else wrong.push(`${label} -> ${got}: ${text}`);
  }
  const acc = ok / HOLDOUT.length;
  console.log(`holdout accuracy ${(acc * 100).toFixed(1)}% (${ok}/${HOLDOUT.length})`);
  if (wrong.length) console.log(wrong.join('\n'));
  assert.ok(acc >= 0.75, `accuracy too low: ${acc}`);
});

test('life-threatening rescue outranks a food request and an offer', () => {
  const a = T.analyze(model, { text: 'Trapped on roof with 2 kids and grandmother, water rising, please send boat' });
  const b = T.analyze(model, { text: 'need some food packets for tomorrow' });
  const c = T.analyze(model, { text: 'I have a boat and can volunteer, contact me' });
  assert.equal(a.label, 'rescue');
  assert.ok(a.urgency > b.urgency && b.urgency > c.urgency, `${a.urgency} ${b.urgency} ${c.urgency}`);
  assert.equal(a.level, 'critical');
  assert.ok(a.reasons.includes('people trapped'));
  assert.ok(a.reasons.includes('children present'));
});

test('Devanagari urgency cues match', () => {
  const r = T.scoreUrgency('मेरी माँ बेहोश हैं', 'medical');
  assert.ok(r.reasons.includes('person unconscious / not breathing'));
});

test('unconscious forces medical label', () => {
  assert.equal(T.analyze(model, { text: 'my uncle is behosh at home, water everywhere' }).label, 'medical');
});

test('resolved / safe messages get low urgency', () => {
  const r = T.analyze(model, { text: 'we are safe now, already rescued, thank you' });
  assert.ok(r.urgency < 25, String(r.urgency));
});

test('extract phones, people, location', () => {
  const t = 'Call +91 98765 43210 or 9123456780. 12 people near Shiv Mandir, PIN 682001';
  assert.deepEqual(T.extractPhones(t).sort(), ['9123456780', '9876543210']);
  assert.equal(T.extractPeopleCount(t), 12);
  const loc = T.extractLocation(t);
  assert.ok(loc.includes('PIN 682001'));
  assert.ok(loc.some(l => l.startsWith('near Shiv Mandir')));
  assert.equal(T.extractPeopleCount('family of five stuck'), 5);
  assert.equal(T.extractPeopleCount('das log phase hai'), 10);
});

test('WhatsApp Android and iOS exports parse, media lines dropped, multi-line kept', () => {
  const raw = [
    '15/08/24, 9:41 pm - Ravi: Need boat near station',
    'second line of same message',
    '15/08/24, 9:42 pm - Asha: <Media omitted>',
    '[15/08/24, 21:43:05] Meera K: paani chahiye',
  ].join('\n');
  const m = T.parseWhatsApp(raw);
  assert.equal(m.length, 2);
  assert.equal(m[0].sender, 'Ravi');
  assert.match(m[0].text, /second line/);
  assert.equal(m[1].sender, 'Meera K');
  assert.equal(m[1].time, '21:43:05');
});

test('splitPlain splits by blank lines or lines', () => {
  assert.equal(T.splitPlain('a help me\n\nb need water').length, 2);
  assert.equal(T.splitPlain('help me now\nneed water now\nfood please').length, 3);
});

test('duplicates merge by phone and by similar text', () => {
  const msgs = [
    { text: 'Family trapped on roof near bus stand, call 9876543210', sender: 'A' },
    { text: 'FWD: family trapped on roof near bus stand call 9876543210', sender: 'B' },
    { text: 'family on roof near bus stand still waiting, please help 9876543210', sender: 'C' },
    { text: 'need drinking water at school camp', sender: 'D' },
  ];
  const r = T.buildCases(model, msgs);
  assert.equal(r.cases.length, 2);
  assert.equal(r.merged, 2);
  const roof = r.cases.find(c => c.phones.includes('9876543210'));
  assert.equal(roof.reports.length, 3);
  // importing the same messages again adds nothing new
  const again = T.buildCases(model, msgs, r.cases);
  assert.equal(again.cases.length, 2);
  assert.equal(again.cases.find(c => c.id === roof.id).reports.length, 3);
});

test('sortCases: open before resolved, then by urgency', () => {
  const s = T.sortCases([
    { id: 1, status: 'resolved', urgency: 99, created: 1 },
    { id: 2, status: 'new', urgency: 30, created: 1 },
    { id: 3, status: 'new', urgency: 80, created: 2 },
  ]);
  assert.deepEqual(s.map(c => c.id), [3, 2, 1]);
});

test('mergeCaseFiles: newest update wins, junk ignored', () => {
  const local = [{ id: 'x', text: 'a', updated: 5, status: 'new' }];
  const inc = [{ id: 'x', text: 'a', updated: 9, status: 'resolved' }, { id: 'y', text: 'b', updated: 1 }, { foo: 1 }, null];
  const r = T.mergeCaseFiles(local, inc);
  assert.equal(r.cases.length, 2);
  assert.equal(r.cases.find(c => c.id === 'x').status, 'resolved');
  assert.equal(r.added, 1);
  assert.equal(r.updated, 1);
});

test('CSV escapes quotes and blocks formula injection', () => {
  const csv = T.toCSV([{ urgency: 1, level: 'low', label: 'info', status: 'new', assignee: '', people: 0, phones: [], location: [], reasons: [], reports: [{}], sender: '=HYPERLINK("x")', date: '', time: '', text: 'say "hi"', notes: '' }]);
  assert.match(csv, /"'=HYPERLINK\(""x""\)"/);
  assert.match(csv, /"say ""hi"""/);
});

// ---- regressions from AUDIT.md ----
test('negated safe/offer cues do not push real requests down', () => {
  const a = T.analyze(model, { text: 'We are not safe now, water entering house, please send boat' });
  assert.ok(a.urgency >= 45, 'not safe: ' + a.urgency);
  assert.ok(!a.reasons.includes('reported safe / resolved'));
  const b = T.analyze(model, { text: 'Please get us rescued, family of five trapped on roof' });
  assert.ok(!b.reasons.includes('reported safe / resolved'));
  const c = T.analyze(model, { text: 'No doctor available, pregnant woman in labour' });
  assert.ok(c.urgency >= 45 && !c.reasons.some(r => /offer/.test(r)), 'no doctor: ' + c.urgency);
  const d = T.analyze(model, { text: 'Who can help? 20 people stuck near the bridge' });
  assert.ok(!d.reasons.some(r => /offer/.test(r)));
  const e = T.analyze(model, { text: 'We have no food and no water since 2 days' });
  assert.ok(!e.reasons.some(r => /offer/.test(r)));
  const f = T.analyze(model, { text: 'hum safe nahi hai, paani badh raha hai' });
  assert.ok(!f.reasons.includes('reported safe / resolved'));
  assert.notEqual(T.analyze(model, { text: 'need shelter, no bleeding, all fine otherwise' }).label, 'medical');
});

test('different wards / villages are not merged; same coordinator phone with unrelated text is not merged', () => {
  const r1 = T.buildCases(model, [{ text: 'Need food at Ward 7 camp' }, { text: 'Need food at Ward 9 camp' }]);
  assert.equal(r1.cases.length, 2);
  const r2 = T.buildCases(model, [{ text: '5 log phanse hai Ramnagar, boat bhejo' }, { text: '5 log phanse hai Shivnagar, boat bhejo' }]);
  assert.equal(r2.cases.length, 2);
  const r3 = T.buildCases(model, [{ text: '4 people trapped in Rampur, call 9000000009' }, { text: 'food needed in Sitapur camp, call 9000000009' }]);
  assert.equal(r3.cases.length, 2);
});

test('sanitizeCase repairs or rejects broken imported cases', () => {
  assert.equal(T.sanitizeCase(null), null);
  assert.equal(T.sanitizeCase({ id: 5, text: 'x' }), null);
  const c = T.sanitizeCase({ id: 'a', text: 'help', level: 'a b', urgency: 500, status: 'x', label: 'evil', reports: [null, { text: 'help' }], phones: ['9000000001', 5, 'abc'], reasons: 'nope' });
  assert.equal(c.level, 'critical');
  assert.equal(c.urgency, 100);
  assert.equal(c.status, 'new');
  assert.equal(c.label, 'info');
  assert.equal(c.reports.length, 1);
  assert.deepEqual(c.phones, ['9000000001']);
  assert.deepEqual(c.reasons, []);
});

test('extraction edge cases from audit', () => {
  assert.ok(!T.scoreUrgency('3 year old son has fever', 'medical').reasons.includes('elderly / disabled person'));
  assert.ok(T.scoreUrgency('75 years old man alone', 'rescue').reasons.includes('elderly / disabled person'));
  assert.ok(!T.scoreUrgency('road in phase 2 is closed', 'info').reasons.includes('people trapped'));
  assert.equal(T.extractPeopleCount('30 elderly residents in the hall'), 30);
  assert.deepEqual(T.extractPhones('account 12345678901234'), []);
  assert.ok(!T.extractLocation('need 500 000 rupees').some(l => l.startsWith('PIN')));
  assert.equal(T.parseWhatsApp('15/08/24, 9:41 pm - Ravi: boat needed\n15/08/24, 9:42 pm - Priya left')[0].text, 'boat needed');
  assert.match(T.toCSV([{ reports: [], phones: [], location: [], reasons: [], text: '\t=1+1' }]), /"'\t=1\+1"/);
});