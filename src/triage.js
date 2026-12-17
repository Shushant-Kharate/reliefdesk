// ReliefDesk triage engine: pure functions, no DOM, runs in the browser and in Node.
// Everything here works offline: no network calls, no API keys.

export const CATEGORIES = ['rescue', 'medical', 'food', 'water', 'shelter', 'missing', 'info'];

export const CATEGORY_LABELS = {
  rescue: 'Rescue / evacuation',
  medical: 'Medical',
  food: 'Food',
  water: 'Drinking water',
  shelter: 'Shelter / supplies',
  missing: 'Missing person',
  info: 'Info / offer / other',
};

// Hinglish and Hindi words are mapped to a shared English token so the model
// learns one feature for "paani", "pani", "पानी" and "water".
const SYNONYMS = {
  paani: 'water', pani: 'water', 'पानी': 'water', jal: 'water',
  khana: 'food', khaana: 'food', 'खाना': 'food', bhojan: 'food', ration: 'food', rashan: 'food',
  dawai: 'medicine', dawa: 'medicine', dava: 'medicine', 'दवा': 'medicine', 'दवाई': 'medicine', medicines: 'medicine', tablets: 'medicine',
  bachao: 'help', bachaao: 'help', 'बचाओ': 'help', madad: 'help', 'मदद': 'help', sahayata: 'help',
  bachcha: 'child', bachche: 'child', baccha: 'child', bacche: 'child', bachhe: 'child', 'बच्चा': 'child', 'बच्चे': 'child', kids: 'child', children: 'child', baby: 'infant', infant: 'infant', newborn: 'infant',
  budhe: 'elderly', buzurg: 'elderly', 'बुजुर्ग': 'elderly', old: 'elderly', aged: 'elderly', grandmother: 'elderly', grandfather: 'elderly', dadi: 'elderly', dada: 'elderly', nani: 'elderly', nana: 'elderly',
  phase: 'trapped', phanse: 'trapped', fase: 'trapped', fanse: 'trapped', 'फंसे': 'trapped', stuck: 'trapped', stranded: 'trapped',
  chhat: 'roof', 'छत': 'roof', terrace: 'roof', rooftop: 'roof',
  ghar: 'house', 'घर': 'house', home: 'house',
  naav: 'boat', nav: 'boat', boats: 'boat',
  doctor: 'doctor', daktar: 'doctor', hospital: 'hospital', aspatal: 'hospital',
  lapata: 'missing', laapata: 'missing', 'लापता': 'missing', kho: 'missing', untraceable: 'missing', unreachable: 'missing',
  kambal: 'blanket', blankets: 'blanket', tent: 'tent', tents: 'tent', kapde: 'clothes', clothes: 'clothes',
  bhook: 'hungry', bhookh: 'hungry', bhukh: 'hungry', starving: 'hungry',
  pregnant: 'pregnant', garbhvati: 'pregnant', delivery: 'pregnant', labour: 'pregnant', labor: 'pregnant',
  behosh: 'unconscious', 'बेहोश': 'unconscious', unresponsive: 'unconscious',
  khoon: 'bleeding', blood: 'bleeding', bleed: 'bleeding',
  badh: 'flood', baadh: 'flood', 'बाढ़': 'flood', flooding: 'flood', flooded: 'flood',
  increasing: 'rising',
};

const STOPWORDS = new Set(('a an the is are was were be been am i we you he she they it of to in on at for and or but with from by ' +
  'this that these those my our your their me us please pls plz sir madam ji hai hain ho hu hoon ka ki ke ko se me mein par aur ya bhi ' +
  'hum humara hamara mera meri mere yaha yahan waha wahan koi kuch abhi jaldi bhai bhaiya didi').split(' '));

export function normalize(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/https?:\/\/\S+/g, ' ')
    .replace(/[^\p{L}\p{M}\p{N}\s]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

export function tokenize(text) {
  const out = [];
  for (const raw of normalize(text).split(' ')) {
    if (!raw || STOPWORDS.has(raw)) continue;
    if (/^\d+$/.test(raw)) continue; // numbers are handled by the extractor, not the classifier
    const t = SYNONYMS[raw] || raw;
    out.push(t);
  }
  return out;
}

// ---------------- Naive Bayes ----------------

export function trainNB(examples) {
  const model = { docCount: {}, tokenCount: {}, totalTokens: {}, vocab: new Set(), n: 0 };
  for (const c of CATEGORIES) { model.docCount[c] = 0; model.tokenCount[c] = {}; model.totalTokens[c] = 0; }
  for (const ex of examples) {
    if (!CATEGORIES.includes(ex.label)) continue;
    model.n++;
    model.docCount[ex.label]++;
    const toks = tokenize(ex.text);
    // bigrams help with phrases like "water rising", "no food"
    const feats = toks.concat(toks.slice(1).map((t, i) => toks[i] + '_' + t));
    for (const f of feats) {
      model.vocab.add(f);
      model.tokenCount[ex.label][f] = (model.tokenCount[ex.label][f] || 0) + 1;
      model.totalTokens[ex.label]++;
    }
  }
  return model;
}

export function classify(model, text) {
  const toks = tokenize(text);
  const feats = toks.concat(toks.slice(1).map((t, i) => toks[i] + '_' + t));
  const V = model.vocab.size || 1;
  const logp = {};
  for (const c of CATEGORIES) {
    let lp = Math.log((model.docCount[c] + 1) / (model.n + CATEGORIES.length));
    for (const f of feats) {
      if (!model.vocab.has(f)) continue;
      lp += Math.log(((model.tokenCount[c][f] || 0) + 1) / (model.totalTokens[c] + V));
    }
    logp[c] = lp;
  }
  const max = Math.max(...Object.values(logp));
  let sum = 0;
  const probs = {};
  for (const c of CATEGORIES) { probs[c] = Math.exp(logp[c] - max); sum += probs[c]; }
  for (const c of CATEGORIES) probs[c] /= sum;
  const ranked = CATEGORIES.slice().sort((a, b) => probs[b] - probs[a]);
  const known = feats.filter(f => model.vocab.has(f)).length;
  return { label: ranked[0], confidence: probs[ranked[0]], probs, ranked, knownFeatures: known };
}

// ---------------- Urgency ----------------
// Unicode-safe whole-word match on normalized text (\b does not work for Devanagari).
export function w(alts) { return new RegExp('(?:^|\\s)(?:' + alts + ')(?=\\s|$)', 'u'); }
// Words that cancel a cue when they come just before it ("not safe", "no bleeding", "who can help")
// or, for Hindi, just after it ("safe nahi").
const NEG_BEFORE = new Set(['not', 'no', 'never', 'nahi', 'nahin', 'na', 'without', 'who', 'anyone', 'anybody', 'koi', 'any', 'nobody', 'isnt', 'arent', 'dont']);
const NEG_AFTER = new Set(['nahi', 'nahin', 'na', 'not']);
export function hasCue(re, n, negatable = true) {
  const g = new RegExp(re.source, 'gu');
  let m;
  while ((m = g.exec(n))) {
    if (!negatable) return true;
    const start = m.index + (m[0].startsWith(' ') ? 1 : 0);
    const before = n.slice(0, start).trim().split(' ').pop();
    const after = n.slice(m.index + m[0].length).trim().split(' ')[0];
    if (!NEG_BEFORE.has(before) && !NEG_AFTER.has(after)) return true;
    g.lastIndex = m.index + 1;
  }
  return false;
}
// Each cue: pattern on the normalized text, points, and a reason a volunteer can read.
export const URGENCY_CUES = [
  { re: w('trapped|stuck|stranded|phase hai|phase hain|phase hue|phanse|fase|fanse|फंसे|kudungi|kudungiyirikkunnu|cannot get out|cant get out|can not get out'), pts: 25, why: 'people trapped' },
  { re: w('on roof|on the roof|on our roof|on terrace|on the terrace|rooftop|chhat par|chhat pe|छत पर|terrace par|terrace pe|terrace il|terrace mein'), pts: 15, why: 'sheltering on a roof' },
  { re: w('rising|water entering|entering house|vellam kayarunnu|badh raha|badh rha|increasing|neck deep|chest deep|gale tak|chhati tak|second floor|first floor'), pts: 20, why: 'water level rising / deep' },
  { re: w('unconscious|behosh|बेहोश|unresponsive'), pts: 35, why: 'person unconscious / not breathing' },
  { re: w('not breathing|saans nahi|saans nahin'), pts: 35, why: 'person unconscious / not breathing', plain: true },
  { re: w('bleeding|khoon|blood|fracture|injured|injury|ghayal|chot'), pts: 20, why: 'injury / bleeding' },
  { re: w('heart attack|chest pain|seene me dard|stroke|seizure|daura|snake bite|saanp|snakebite'), pts: 30, why: 'medical emergency' },
  { re: w('pregnant|labour|labor|delivery|garbhvati'), pts: 20, why: 'pregnant woman' },
  { re: w('infant|baby|babies|newborn|child|children|kids|boy|girl|beta|beti|bachcha|bachche|baccha|bacche|bachhe|बच्चा|बच्चे'), pts: 10, why: 'children present' },
  { re: w('elderly|old man|old woman|old lady|old couple|old people|old parents|aged|(?:6[5-9]|[7-9]\\d) (?:years|year|yrs|saal)|buzurg|budhe|बुजुर्ग|dadi|dada|nani|nana|grandmother|grandfather|bedridden|wheelchair|disabled|divyang|cannot walk|cant walk|ammachi|appachan'), pts: 12, why: 'elderly / disabled person' },
  { re: w('dialysis|insulin|oxygen|ventilator|diabetic'), pts: 18, why: 'depends on medicine / oxygen' },
  { plain: true, re: w('no food|khana nahi|bhookh|bhook|hungry|starving|2 days|two days|3 days|three days|do din|teen din'), pts: 10, why: 'without food for long' },
  { plain: true, re: w('no water|paani nahi|pani nahi|drinking water'), pts: 10, why: 'no drinking water' },
  { re: w('battery low|phone dying|last message|battery khatam'), pts: 8, why: 'phone battery dying' },
  { re: w('urgent|emergency|sos|asap|immediately|turant|jaldi|please help|help help|bachao|बचाओ'), pts: 8, why: 'marked urgent by sender' },
  { re: w('night|dark|andhera|raat'), pts: 5, why: 'night / no light' },
];

const NEGATIVE_CUES = [
  { re: w('volunteer|volunteers|volunteering|offering|donate|donation|i can provide|we can provide|i can help|we can help|ready to help|contact for help|i have a boat|we have boats|have a boat and'), pts: -25, why: 'looks like an offer of help, not a request' },
  { re: w('safe now|we are safe|are safe|is safe|been rescued|got rescued|reached safely|resolved|no longer needed|already rescued|sab safe|safe hai|safe hain'), pts: -40, why: 'reported safe / resolved' },
  { re: w('forward|fwd|forwarded|share maximum|plz share'), pts: -5, why: 'forwarded message (verify)' },
];

const BASE_BY_CATEGORY = { rescue: 40, medical: 40, missing: 30, water: 25, food: 20, shelter: 15, info: 5 };

export function scoreUrgency(text, category) {
  const n = normalize(text);
  const reasons = [];
  let score = BASE_BY_CATEGORY[category] ?? 10;
  for (const cue of URGENCY_CUES) if (hasCue(cue.re, n, !cue.plain) && !reasons.includes(cue.why)) { score += cue.pts; reasons.push(cue.why); }
  for (const cue of NEGATIVE_CUES) if (hasCue(cue.re, n)) { score += cue.pts; reasons.push(cue.why); }
  const people = extractPeopleCount(text);
  if (people >= 10) { score += 10; reasons.push(`${people} people`); }
  else if (people >= 4) { score += 5; reasons.push(`${people} people`); }
  score = Math.max(0, Math.min(100, Math.round(score)));
  return { score, reasons, level: score >= 70 ? 'critical' : score >= 45 ? 'high' : score >= 25 ? 'medium' : 'low' };
}

// ---------------- Extraction ----------------

export function extractPhones(text) {
  const found = new Set();
  const re = /(?<!\d)(?:\+?91[\s-]?|0)?([6-9]\d{4}[\s-]?\d{5})(?!\d)/g;
  let m;
  while ((m = re.exec(String(text || '')))) found.add(m[1].replace(/[\s-]/g, ''));
  return [...found];
}

const WORD_NUMS = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10, twelve: 12, fifteen: 15, twenty: 20, fifty: 50,
  ek: 1, do: 2, teen: 3, char: 4, chaar: 4, paanch: 5, panch: 5, chhe: 6, saat: 7, aath: 8, nau: 9, das: 10, bees: 20, pachas: 50 };
const PEOPLE_WORDS = '(?:people|persons|person|members|member|log|logon|family members|families|adults|adult|kids|children|child|babies|bachche|bacche|ladies|women|men|students|logo|residents|villagers|patients|elders|senior citizens|workers)';

export function extractPeopleCount(text) {
  const n = normalize(text);
  let best = 0;
  const re = new RegExp(`\\b(\\d{1,4}|${Object.keys(WORD_NUMS).join('|')})\\s+(?:\\w+\\s+){0,2}${PEOPLE_WORDS}\\b`, 'g');
  let m;
  while ((m = re.exec(n))) {
    const v = /^\d+$/.test(m[1]) ? parseInt(m[1], 10) : WORD_NUMS[m[1]];
    if (v && v < 5000) best = Math.max(best, v);
  }
  const fam = n.match(/\bfamily of (\d{1,2}|\w+)\b/);
  if (fam) { const v = /^\d+$/.test(fam[1]) ? +fam[1] : WORD_NUMS[fam[1]]; if (v) best = Math.max(best, v); }
  return best;
}

export function extractLocation(text) {
  const s = String(text || '');
  const hints = [];
  const pin = s.match(/(?<![\d₹.,])\b[1-9]\d{5}\b(?![.,]?\d)/g);
  if (pin) for (const p of pin) hints.push('PIN ' + p.replace(/\s/g, ''));
  const near = s.match(/\b(?:near|opp(?:osite)?\.?|behind|beside|next to|ke paas|ke pass|ke peeche|ke samne)\s+([^,.;\n]{3,40})/i);
  if (near) hints.push(near[0].trim());
  const at = s.match(/\b(?:at|in|location|loc|address|area|village|gaon|gali|street|road|nagar|colony)[:\s]+([A-Z][^,.;\n]{2,40})/);
  if (at) hints.push(at[0].trim());
  const geo = s.match(/(-?\d{1,2}\.\d{3,}),\s*(-?\d{1,3}\.\d{3,})/);
  if (geo) hints.push(`GPS ${geo[1]},${geo[2]}`);
  const maps = s.match(/https?:\/\/(?:maps\.app\.goo\.gl|goo\.gl\/maps|www\.google\.com\/maps)\S+/);
  if (maps) hints.push(maps[0]);
  return [...new Set(hints)].slice(0, 4);
}

// ---------------- Duplicates ----------------

export function vectorize(text) {
  const v = new Map();
  for (const t of tokenize(text)) v.set(t, (v.get(t) || 0) + 1);
  return v;
}

export function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (const [, x] of a) na += x * x;
  for (const [, y] of b) nb += y * y;
  for (const [k, x] of a) if (b.has(k)) dot += x * b.get(k);
  return na && nb ? dot / Math.sqrt(na * nb) : 0;
}

// Numbers matter for telling places apart ("Ward 7" vs "Ward 9"), so they are compared separately.
export function numberTokens(text) {
  return new Set((normalize(text).match(/\d+/g) || []).filter(d => d.length < 10));
}

// Two location hints point to the same place if most words of the shorter one appear in the other.
function sameplace(x, y) {
  const drop = new Set(['near', 'at', 'in', 'opp', 'opposite', 'behind', 'beside', 'next', 'to', 'ke', 'paas', 'pass', 'call', 'the']);
  const tx = normalize(x).split(' ').filter(t => t && !drop.has(t) && !/^\d{10}$/.test(t));
  const ty = new Set(normalize(y).split(' ').filter(t => t && !drop.has(t) && !/^\d{10}$/.test(t)));
  if (!tx.length || !ty.size) return true;
  const shared = tx.filter(t => ty.has(t)).length;
  return shared / Math.min(tx.length, ty.size) >= 0.6;
}

// a, b: { phones, vec, nums, location }
export function isDuplicate(a, b, threshold = 0.72) {
  const sim = cosine(a.vec, b.vec);
  // Different numbers mentioned (ward, sector, house no.) or different places: keep apart.
  if (a.nums && b.nums && a.nums.size && b.nums.size && [...a.nums].some(x => !b.nums.has(x))) return false;
  if (a.location && b.location && a.location.length && b.location.length && !a.location.some(x => b.location.some(y => sameplace(x, y)))) return false;
  // Same phone: merge only if the texts are also related (one coordinator may send many different requests).
  if (a.phones.some(p => b.phones.includes(p))) return sim >= 0.4;
  // Different phone numbers on both sides: different senders in need, keep apart.
  if (a.phones.length && b.phones.length) return false;
  const short = Math.min(a.vec.size, b.vec.size) < 6;
  return sim >= (short ? 0.9 : threshold);
}

// ---------------- WhatsApp export parser ----------------
// Handles the common Android and iOS export lines, e.g.
// "12/08/24, 9:41 pm - Ravi: text"  and  "[12/08/24, 21:41:05] Ravi: text"
const WA_LINE = /^‎?\[?(\d{1,2}[\/.-]\d{1,2}[\/.-]\d{2,4}),?\s+(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[apAP]\.?\s?[mM]\.?)?)\]?\s*(?:-\s*)?([^:]{1,60}):\s([\s\S]*)$/;

const WA_SYSTEM = /^\u200e?\[?\d{1,2}[\/.-]\d{1,2}[\/.-]\d{2,4},?\s+\d{1,2}:\d{2}/;

export function parseWhatsApp(raw) {
  const lines = String(raw || '').replace(/\r\n?/g, '\n').split('\n');
  const msgs = [];
  for (const line of lines) {
    const m = line.match(WA_LINE);
    if (m) {
      msgs.push({ date: m[1], time: m[2].replace(/\s+/g, ' '), sender: m[3].trim(), text: m[4].trim() });
    } else if (WA_SYSTEM.test(line)) {
      continue;
    } else if (msgs.length && line.trim()) {
      msgs[msgs.length - 1].text += '\n' + line.trim();
    }
  }
  return msgs.filter(m => !/^(<media omitted>|image omitted|video omitted|this message was deleted|messages and calls are end-to-end encrypted)/i.test(m.text));
}

// Plain paste: one message per blank-line-separated block, or per line if no blank lines.
export function splitPlain(raw) {
  const s = String(raw || '').replace(/\r\n?/g, '\n').trim();
  if (!s) return [];
  if (s.split('\n').some(l => WA_LINE.test(l))) return parseWhatsApp(s);
  const blocks = /\n\s*\n/.test(s) ? s.split(/\n\s*\n/) : s.split('\n');
  return blocks.map(t => t.trim()).filter(t => t.length > 3).map(text => ({ date: '', time: '', sender: '', text }));
}

// ---------------- Full pipeline ----------------

let idCounter = 0;
export function makeId(text) {
  let h = 2166136261;
  for (const ch of String(text)) { h ^= ch.codePointAt(0); h = Math.imul(h, 16777619); }
  return 'c' + (h >>> 0).toString(36) + (idCounter++).toString(36);
}

export function analyze(model, msg) {
  const cls = classify(model, msg.text);
  let label = cls.label;
  // Safety override: life-threatening cues always surface as rescue/medical even if the model is unsure.
  const n = normalize(msg.text);
  if (hasCue(w('unconscious|behosh|बेहोश|heart attack|snake bite|snakebite|bleeding|labour|labor|seizure'), n) || hasCue(w('not breathing|saans nahi'), n, false)) label = 'medical';
  const urg = scoreUrgency(msg.text, label);
  return {
    label,
    confidence: label === cls.label ? cls.confidence : cls.probs[label],
    probs: cls.probs,
    lowConfidence: cls.confidence < 0.5 || cls.knownFeatures < 2,
    urgency: urg.score,
    level: urg.level,
    reasons: urg.reasons,
    phones: extractPhones(msg.text),
    people: extractPeopleCount(msg.text),
    location: extractLocation(msg.text),
  };
}

// Turn messages into cases, merging duplicates into the first matching case.
export function buildCases(model, messages, existing = []) {
  const cases = existing.map(c => ({ ...c, vec: vectorize(c.text), nums: numberTokens(c.text) }));
  let added = 0, merged = 0;
  for (const msg of messages) {
    const a = analyze(model, msg);
    const probe = { phones: a.phones, vec: vectorize(msg.text), nums: numberTokens(msg.text), location: a.location };
    const dup = cases.find(c => c.status !== 'resolved' && isDuplicate(probe, c));
    if (dup) {
      if (dup.reports.some(r => r.text === msg.text && r.sender === msg.sender && r.time === msg.time)) continue;
      dup.reports.push({ text: msg.text, sender: msg.sender, date: msg.date, time: msg.time });
      dup.phones = [...new Set([...dup.phones, ...a.phones])];
      dup.people = Math.max(dup.people, a.people);
      dup.location = [...new Set([...dup.location, ...a.location])].slice(0, 5);
      dup.reasons = [...new Set([...dup.reasons, ...a.reasons])];
      dup.urgency = Math.min(100, Math.max(dup.urgency, a.urgency) + 3);
      dup.level = levelOf(dup.urgency);
      dup.updated = Date.now();
      merged++;
      continue;
    }
    cases.push({
      id: makeId(msg.text + msg.sender + msg.time),
      text: msg.text, sender: msg.sender, date: msg.date, time: msg.time,
      ...a,
      reports: [{ text: msg.text, sender: msg.sender, date: msg.date, time: msg.time }],
      status: 'new', assignee: '', notes: '', corrected: false,
      created: Date.now(), updated: Date.now(),
      vec: probe.vec, nums: probe.nums,
    });
    added++;
  }
  return { cases: cases.map(({ vec, nums, ...c }) => c), added, merged };
}

export function sortCases(cases) {
  const st = { new: 0, assigned: 1, resolved: 2 };
  return cases.slice().sort((a, b) => (st[a.status] - st[b.status]) || (b.urgency - a.urgency) || (a.created - b.created));
}

// Merge a case file from another device: newest "updated" wins per case id.
export function mergeCaseFiles(local, incoming) {
  const map = new Map(local.map(c => [c.id, c]));
  let added = 0, updated = 0;
  for (const c of incoming) {
    if (!c || !c.id || typeof c.text !== 'string') continue;
    const cur = map.get(c.id);
    if (!cur) { map.set(c.id, c); added++; }
    else if ((c.updated || 0) > (cur.updated || 0)) { map.set(c.id, c); updated++; }
  }
  return { cases: [...map.values()], added, updated };
}

export function toCSV(cases) {
  const cols = ['urgency', 'level', 'label', 'status', 'assignee', 'people', 'phones', 'location', 'reasons', 'reports', 'sender', 'date', 'time', 'text', 'notes'];
  const esc = v => {
    let s = Array.isArray(v) ? v.join('; ') : String(v ?? '');
    if (/^[\s]*[=+\-@]/.test(s) || /^[\t\r]/.test(s)) s = "'" + s; // stop spreadsheet formula injection
    return '"' + s.replace(/"/g, '""') + '"';
  };
  const rows = cases.map(c => cols.map(k => esc(k === 'reports' ? c.reports.length : c[k])).join(','));
  return cols.join(',') + '\n' + rows.join('\n');
}

export function levelOf(score) { return score >= 70 ? 'critical' : score >= 45 ? 'high' : score >= 25 ? 'medium' : 'low'; }

// Returns a clean copy of a case from storage or an imported file, or null if it is unusable.
export function sanitizeCase(c) {
  if (!c || typeof c !== 'object' || typeof c.id !== 'string' || !c.id || typeof c.text !== 'string') return null;
  const str = v => (typeof v === 'string' ? v.slice(0, 5000) : '');
  const strs = v => (Array.isArray(v) ? v.filter(x => typeof x === 'string').map(x => x.slice(0, 300)).slice(0, 20) : []);
  const num = (v, d = 0) => (typeof v === 'number' && Number.isFinite(v) ? v : d);
  const urgency = Math.max(0, Math.min(100, Math.round(num(c.urgency))));
  const reports = (Array.isArray(c.reports) ? c.reports : [])
    .filter(r => r && typeof r === 'object' && typeof r.text === 'string')
    .map(r => ({ text: str(r.text), sender: str(r.sender), date: str(r.date), time: str(r.time) }))
    .slice(0, 200);
  if (!reports.length) reports.push({ text: str(c.text), sender: str(c.sender), date: str(c.date), time: str(c.time) });
  return {
    id: c.id.slice(0, 64), text: str(c.text), sender: str(c.sender), date: str(c.date), time: str(c.time),
    label: CATEGORIES.includes(c.label) ? c.label : 'info',
    confidence: Math.max(0, Math.min(1, num(c.confidence))),
    lowConfidence: !!c.lowConfidence,
    urgency, level: levelOf(urgency),
    reasons: strs(c.reasons), phones: strs(c.phones).filter(p => /^\d{10}$/.test(p)), location: strs(c.location),
    people: Math.max(0, Math.min(100000, Math.round(num(c.people)))),
    reports,
    status: ['new', 'assigned', 'resolved'].includes(c.status) ? c.status : 'new',
    assignee: str(c.assignee).slice(0, 80), notes: str(c.notes), corrected: !!c.corrected,
    created: num(c.created, Date.now()), updated: num(c.updated, 0),
  };
}