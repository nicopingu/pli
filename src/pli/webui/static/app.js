'use strict';
/* PLI settings and monitoring page. No build step, no dependency. Every text goes through textContent. */

const I18N = {
  en: {
    monitor: 'Inference', live: 'Live settings', settings: 'All settings', backups: 'Backups', guards: 'Guards',
    search: 'Search models & LoRAs', searchHelp: 'LoRA and models on Civitai and Hugging Face. A result that evokes a minor is never shown. Add one to the library with pli lora add.', searchQ: 'words', searchGo: 'Search', searchNone: 'No result.', searchNsfw: 'show NSFW (hidden by default; never anything that evokes a minor)', presets: 'stated by the page',
    unlock: 'Unlock', token: 'Token', logout: 'Lock', unlocked: 'Changes unlocked',
    readonly: 'Read-only: enter the admin token to change settings.',
    wrongtoken: 'Wrong token', model: 'Model', memory: 'Memory', throughput: 'Throughput', queue: 'Queue',
    requests: 'Requests in progress', history: 'Recent requests', gen: 'Generation children',
    none: 'nothing', decoding: 'decoding', prefilling: 'prefilling', waiting: 'waiting', level: 'level', origin: 'origin',
    excerpt: 'excerpt', age: 'age (s)', state: 'state', tokens: 'tokens', time: 'time',
    active: 'active', cache: 'cache', peak: 'peak', budget: 'budget', ram: 'machine RAM',
    sampling: 'Sampling defaults', samplingHelp: 'Used when a request does not set the value. Applied at once, saved in the file.',
    maxtokens: 'Reply length (tokens)', save: 'Save', discard: 'Discard', pending: 'unsaved changes',
    priorities: 'Priority by client', prioHelp: 'Level 1 goes ahead of everything (voice assistant), 2 is a person at work (default), 3 is background. A level in the request or its headers wins over this table.',
    client: 'Client', add: 'Add', remove: 'Remove', level1max: 'Level 1 requests at a time',
    saved: 'Saved', appliedLive: 'applied live', needsRestart: 'needs a restart', ckey: 'changes the key of the saved prompt points: the existing ones will not be resumed',
    launchWins: 'a launch argument gives this setting: it wins again at the next start',
    filterSettings: 'Filter the settings', family: 'Family', all: 'all', showObsolete: 'show obsolete', unset: '(not set)', on: 'on', off: 'off',
    badgeLive: 'live', badgeRestart: 'restart', badgeKey: 'key', defaultIs: 'default',
    backupsHelp: 'A copy of the file is made before every change made here. Restoring also saves the current file first.',
    restore: 'Restore', file: 'File', when: 'When', why: 'Reason', restored: 'Restored',
    guardsTitle: 'Guards of image and video generation', minors: 'Minors', persons: 'Real persons',
    always: 'always on, cannot be changed (ACCEPTABLE_USE.md)', persOn: 'on by default',
    secondOpinion: 'second opinion from the general model', namesList: 'list of names', genOff: 'Generation is not enabled in this server.',
    caches: 'Caches', try: 'Try', connection: 'Agents parameters', cacheHelp: 'Limits are saved in the settings file and read at the next start. Use is read now.',
    used: 'in use', limit: 'limit', unknown: 'not measured', setting: 'setting', noteLabel: 'note',
    canvas: 'Canvas', canvasDefault: 'model default', canvasNative: 'forcerendersize (draw at the size asked)',
    tryHelp: 'Send a text, read the answer as it comes, make an image or a voice. Nothing is saved by this page: the texts and results stay in this tab only.',
    sessionEnded: 'The admin session ended (PLI restarted, or it expired): unlock again.', tryLocked: 'Unlock the page with the admin password to try PLI: no API key to type.', tryMore: 'Image, voice and priority', tryModel: 'Answered by', 
    prompt: 'Your text', chat: 'Send', image: 'Make an image', voice: 'Make a voice', stop: 'Stop', priorityLvl: 'Priority level', apiKey: 'API key (only if the server asks for one)',
    notAvail: 'This route is not available on this server', answer: 'Answer',
    address: 'Address', key: 'Key', show: 'Show', hide: 'Hide', copy: 'Copy', copied: 'Copied', keyNotNeeded: 'This server asks for no key: any value works.',
    keyStore: 'Key to show here', keyStoreHelp: 'PLI keeps only digests of its API keys, so it cannot show them. Store here the key you give to clients (kept in the settings file, readable by you only).',
    unconfirmed: 'layout not confirmed yet', needUnlock: 'Unlock the page with the token to see the connection details.',
    adminToken: 'Admin token', oldToken: 'Old token', newToken: 'New token (12 characters or more)', change: 'Change', tokenChanged: 'Token changed: unlock again with the new one.',
    wToken: 'Choose your admin token (12 characters or more)', wTokenNote: 'It is asked to change settings, and kept hashed in the settings file. First unlock this page with the first-start token (file named in the server log).',
    recTitle: 'Models for this Mac', useServer: 'Server: PLI alone (75 % of the memory)', useWorkstation: 'Workstation: shared with your apps (50 %)',
    diskReads: 'models disk reads', category: 'Category', download: 'Download', downloadStarted: 'Download started', downloaded: 'downloaded',
    filesAtOnce: 'files at once', failed: 'failed', lowMemory: 'low memory', cat_text: 'Text', cat_router: 'Router', cat_voice: 'Voice',
    cat_transcription: 'Transcription', cat_image: 'Images',
    profTitle: 'Context profiles (PLI-auto)', profNote: 'The router picks one of these for the first message of each conversation, from the raw message. A profile drops the groups of tools ticked here (a tool no group knows always stays) and keeps the skill categories listed. In observe mode (multi.toml: auto_mode = "observe") nothing changes in the requests: PLI only writes down its plan and the tools really called, shown in the last columns.', profThreshold: 'Router confidence under which the profile is « complet »', profName: 'new profile name', profAdd: 'Add', profDefaults: 'Built-in profiles', profDrops: 'Tool groups dropped', profSkills: 'Skill categories', profPlans: 'First messages', profInside: 'Calls inside', profOutside: 'Called from outside', profDel: 'Remove',
    configsTitle: 'Saved configurations', configsNote: 'Keep the current settings under a name and bring them back later. Bringing one back keeps the current settings first; PLI applies it at the next reload. Same in a terminal: pli config:save NAME, pli config:use NAME.',
    configName: 'name, e.g. laptop', configSave: 'Save current', configUse: 'Use', configUsed: 'Configuration set: reload PLI to apply it', configsNone: 'No saved configuration yet.',
    recNote: 'Image models load on demand: the text model is set aside while they work. * estimated, not measured. Once downloaded, choose the text model below and reload. Same list in a terminal: pli recommend.',
    wTitle: 'Welcome to PLI', wNone: 'Nothing is set up yet. This short setup takes two steps.', wMachine: 'This machine',
    wRam: 'RAM', wBudget: 'memory PLI may use', wFit: 'Largest 4-bit model that fits, roughly', wFitNote: 'leave room for the context caches: take a smaller one if you want long contexts.',
    wGen: 'Do you want image, video and voice generation?', wGenNote: 'It needs a generation file (pli-gen.json) and more memory. The choice is saved; the file comes in a later version of this page.',
    yes: 'Yes', no: 'No', next: 'Next', back: 'Back', finish: 'Save and finish', later: 'Not now', wSaved: 'Settings file created. It loads by itself at the next start with --web.',
    billion: 'billion parameters', where: 'Saved in', lang: 'Language',
  },
};

Object.assign(I18N.en, {
  profiles: 'Profiles', noModelBanner: 'No model is loaded: this is the page alone. Choose a model below, then load it.',
  machine: 'This machine', chip: 'chip', processReserve: 'process reserve', weightsMax: 'room for weights', profileSuggested: 'machine profile PLI would pick',
  budgetExplicit: 'set by PLI_MEMORY_LIMIT_GB', onDisk: 'On this machine', notOnDisk: 'Tested checkpoints not on this machine (nothing is downloaded from here)',
  weights: 'weights', room: 'room left', fits: 'fits', tight: 'tight', no: 'too big', unknownSize: 'size unknown', choose: 'Choose', chosen: 'chosen',
  currentModel: 'Serving now', chosenModel: 'Model to serve', otherModel: 'Another folder or repo id on this machine', check: 'Check and choose',
  useProfile: 'Also use the machine profile', estimateNote: 'An estimate of the weights against the memory budget (as pli plan, without the GPU ceiling). The server measures the caches and the context when it loads.',
  pullHint: 'To get it:', guided: 'Settings read at load', groupDraft: 'Draft', groupContext: 'Context', groupAne: 'Neural Engine',
  reloadTitle: 'Reload', loadTitle: 'Load the model', pendingChanges: 'Changes the reload applies', nothingPending: 'No saved change is waiting: a reload only loads the model again.',
  from: 'now', to: 'after', launchWinsNote: 'given on the command line: it wins, the reload will not change it',
  inFlight: 'requests in progress', force: 'cut them (force)', override: 'load it anyway (it may not fit)', command: 'Command started again',
  backupBefore: 'The settings file is copied to the backups folder first', understand: 'I understand: the server stops, the model loads again and requests wait until it is back',
  reloadNow: 'Reload now', loadNow: 'Load now', cannotReload: 'This process cannot start itself again: restart it by hand.', supervisedNote: 'Under --supervise or --multi this restarts PLI and all its models (the page comes back by itself).',
  activity: 'Activity by model', movements: 'Model movements', machineLive: 'Machine (live, macmon)', noMacmon: 'Live measure off: ',
  kind: 'kind', doing: 'doing', resource: 'resource', event: 'event', duration: 'duration',
  f_repos: 'idle', f_lecture: 'reading the prompt', f_ecriture: 'writing', f_calcul: 'computing', f_chargement: 'loading', f_de_cote: 'set aside', f_arrete: 'stopped', f_pret: 'ready',
  g_texte: 'text', g_image: 'image', g_video: 'video', g_voix: 'voice', g_transcription: 'transcription',
  e_chargement: 'loading', e_charge: 'loaded', e_mise_de_cote: 'set aside (saved to disk)', e_reprise: 'resuming', e_repris: 'resumed', e_decharge: 'unloaded', e_echec: 'failed', e_decharge_inactivite: 'unloaded (inactivity)', e_reveil: 'woken up',
  toExpert: 'Expert view', toNovice: 'Simple view', expertOpen: 'Expert ▸', expertClose: 'Expert ▾', levelHelp: 'Simple view: state, models, try and connection. Expert view: every setting, priorities, caches, profiles, backups, guards.',
  models: 'Models', mainModel: 'main', childDown: 'The general model does not answer now (set aside, loading or stopped): its own parts are missing below.', port: 'port', st_ready: 'ready', st_starting: 'starting', st_stopping: 'stopping', st_stopped: 'stopped',
  restarting: 'Restarting...', restartingText: 'The server stops and starts again. This page comes back by itself.',
  activate: 'Activate', delete: 'Delete', active: 'active', saveCurrent: 'Save the current settings as a profile', profileName: 'Name (letters, digits, _ and -)',
  profilesHelp: 'A profile is a snapshot of the settings (never the keys or tokens). Activating one replaces the settings after a backup.',
  changesIf: 'Activating changes', noChange: 'nothing: the settings are already these', confirm: 'Confirm', cancel: 'Cancel', needsReload: 'needs a reload', deleted: 'Deleted',
  machineProfiles: 'Machine profiles of PLI', keyFromFile: 'This key is the one in the settings file (generated at the first launch). Backups of the file contain it: they are kept private (folder 0700, files 0600).',
  supervise: 'General model (--supervise)', supState: 'state', since: 'since', setAside: 'set aside', resumed: 'resumed', maxwait: 'longest wait', queueByLevel: 'Waiting by level',
  sup_demarrage: 'first load', sup_charge: 'loaded', sup_de_cote: 'set aside for a generation', sup_reprise: 'loading again', downNote: 'The model does not answer now (set aside or loading): the state below comes from the supervisor.',
  loginNeeded: 'Sign in with the admin password to see this page from the network.',
});
// PLI 6: the page is unlocked by the admin password (pli web-password or the setup); the first-start token only
// serves before a password is chosen.
Object.assign(I18N.en, {
  token: 'Admin password', firstToken: 'First-start token', readonly: 'Read-only: enter the admin password to change settings.',
  readonlyFirst: 'Read-only: no admin password yet. Unlock with the first-start token (its file is named in the server log), then choose a password.',
  wrongtoken: 'Wrong password', needUnlock: 'Unlock the page with the admin password to see the connection details.',
  adminToken: 'Admin password', oldToken: 'Current password', newToken: 'New password (12 characters or more)',
  tokenChanged: 'Password changed: unlock again with the new one.', wToken: 'Choose your admin password (12 characters or more)',
  wTokenNote: 'It is asked to change settings, and kept hashed in the settings file. First unlock this page with the first-start token (file named in the server log).',
});
const lang = 'en';
const t = (k) => I18N.en[k] || k;

const S = { tryOut: null, session: null, settings: null, schema: null, state: null, tab: 'monitor', pending: {}, hist: [], filter: { q: '', fam: '', obsolete: false }, wizard: 0, wdata: { generation: false } };
const TABS = ['monitor', 'model', 'profiles', 'live', 'caches', 'settings', 'search', 'try', 'connection', 'backups', 'guards'];
// PLI 7.6.4 (Nicolas 28/11: the expert menus are added to the menu, they should be a sub-menu of « expert »)
const EXPERT_TABS = TABS.filter((k) => !['monitor', 'model', 'try', 'connection'].includes(k));
// PLI 6: the novice page keeps the essentials (state, models, try, connecting the tools and the password)
const NOVICE_TABS = ['monitor', 'model', 'try', 'connection'];
function level() { return (S.session && S.session.level_local) || localStorage.getItem('pli-level') || (S.session && S.session.level) || 'novice'; }
function shownTabs() { return level() === 'expert' ? TABS : NOVICE_TABS; }
async function setLevel(l) {
  localStorage.setItem('pli-level', l);
  if (S.session && S.session.can_write) { try { await api('level', { level: l }); localStorage.removeItem('pli-level'); S.session.level = l; } catch (e) { /* kept in this browser */ } }
  if (!shownTabs().includes(S.tab)) S.tab = 'monitor';
  render();
}

function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') el.className = v;
    else if (k === 'style') el.style.cssText = v;            // CSSOM: the page's CSP refuses style attributes
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (v === true) el.setAttribute(k, '');
    else if (v !== false && v != null) el.setAttribute(k, v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}
const gib = (b) => (b / 1073741824).toFixed(1) + ' GiB';
const clock = (s) => new Date(s * 1000).toLocaleTimeString();

async function api(path, body, timeoutMs) {
  const opt = { credentials: 'same-origin' };
  if (body !== undefined) {
    opt.method = 'POST';
    opt.headers = { 'Content-Type': 'application/json', 'X-PLI-CSRF': (S.session && S.session.csrf) || '' };
    opt.body = JSON.stringify(body);
  }
  let timer = null;
  if (timeoutMs) { const c = new AbortController(); opt.signal = c.signal; timer = setTimeout(() => c.abort(), timeoutMs); }
  let r;
  try { r = await fetch('/ui/api/' + path, opt); } finally { if (timer) clearTimeout(timer); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok && r.status === 401 && data.error && data.error.code === 'token_required' && S.session && S.session.can_write) {
    // PLI 7.6.4: the page still showed « unlocked » after PLI restarted (sessions live in its memory)
    try { S.session = await (await fetch('/ui/api/session', { credentials: 'same-origin' })).json(); } catch (e) { /* kept */ }
    toast(t('sessionEnded'), true);
    setTimeout(render, 0);
  }
  if (!r.ok) throw Object.assign(new Error((data.error && data.error.message) || r.statusText), { status: r.status, code: data.error && data.error.code });
  return data;
}
function toast(text, bad) {
  const n = h('div', { class: bad ? 'err' : '' }, text);
  document.getElementById('toast').append(n);
  setTimeout(() => n.remove(), bad ? 9000 : 5000);
}
async function guarded(fn) {
  try { return await fn(); } catch (e) { toast(e.message, true); return null; }
}
function report(r) {
  const parts = [t('saved')];
  if (r.applied_live && r.applied_live.length) parts.push(t('appliedLive') + ': ' + r.applied_live.join(', '));
  if (r.needs_restart && r.needs_restart.length) parts.push(t('needsRestart') + ': ' + r.needs_restart.join(', '));
  if (r.changes_checkpoint_key && r.changes_checkpoint_key.length) parts.push(t('ckey') + ': ' + r.changes_checkpoint_key.join(', '));
  if (r.launch_argument_wins && r.launch_argument_wins.length) parts.push(t('launchWins') + ': ' + r.launch_argument_wins.join(', '));
  toast(parts.join(' | '));
}

/* ---------- header ---------- */
function drawHeader() {
  document.documentElement.lang = lang;
  const tabs = document.getElementById('tabs');
  const tab = (k) => h('button', { class: k === S.tab ? 'on' : '', onclick: () => { S.tab = k; location.hash = k; render(); } }, t(k));
  const expert = level() === 'expert';
  tabs.replaceChildren(...NOVICE_TABS.map(tab),
    h('button', { class: 'level' + (expert ? ' on-level' : ''), title: t('levelHelp'), 'aria-expanded': expert ? 'true' : 'false',
      onclick: () => setLevel(expert ? 'novice' : 'expert') }, expert ? t('expertClose') : t('expertOpen')));
  let sub = document.getElementById('subtabs');
  if (!sub) { sub = h('nav', { id: 'subtabs' }); document.querySelector('header.bar-top').after(sub); }
  sub.hidden = !expert;
  sub.replaceChildren(...(expert ? EXPERT_TABS.map(tab) : []));
  const auth = document.getElementById('auth');
  if (S.session && S.session.can_write) {
    auth.replaceChildren(h('span', { class: 'ok' }, t('unlocked') + ' '), h('button', { class: 'secondary outline', onclick: logout }, t('logout')));
  } else {
    const label = S.session && S.session.password_set ? t('token') : t('firstToken');   // PLI 6: the admin password unlocks
    const inp = h('input', { type: 'password', placeholder: label, autocomplete: 'current-password', 'aria-label': label });
    const go = () => login(inp.value);
    inp.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
    auth.replaceChildren(inp, h('button', { class: 'primary', onclick: go }, t('unlock')));
  }
  const banner = document.getElementById('banner');
  banner.hidden = !!(S.session && S.session.can_write);
  banner.textContent = S.session && S.session.password_set === false ? t('readonlyFirst') : t('readonly');
}
async function login(token) {
  try {
    await api('login', { token });
    S.session = await api('session');
    toast(t('unlocked'));
    S.settings = null;
    render();
  } catch (e) { toast(e.code === 'token_wrong' ? t('wrongtoken') : e.message, true); }
}
async function logout() { await guarded(() => api('logout', {})); S.session = await api('session'); render(); }

/* ---------- inference view (PLI 6): what runs where, step by step ---------- */
Object.assign(I18N.en, {
  inference: 'Inference', cpu: 'CPU', gpu: 'GPU', ane: 'Neural Engine', ramCard: 'Memory', rw: 'Reading / writing',
  aneOn: 'active', aneOff: 'idle', usedBy: 'used by', noOne: 'nobody', swap: 'swap', read: 'read', written: 'written',
  path: 'Requests', st_queue: 'Queue', st_load: 'Loading', st_read: 'Reading', st_write: 'Writing / computing', st_done: 'Done',
  inMemory: 'Models in memory', moves: 'Movements', cancelReq: 'Stop this generation', cancelled: 'Stopped',
  firstToken: 'first token', cachedOf: 'resumed', perStep: 's/step', steps: 'steps', wall: 'total',
  ev_loading: 'loading', ev_loaded: 'loaded', ev_unloaded: 'unloaded', ev_set_aside: 'set aside', ev_resuming: 'reloading', ev_reloaded: 'reloaded', ev_failed: 'failed',
  ev_snapshot: 'snapshot kept', ev_snapshot_system: 'system prompt snapshot', ev_snapshot_disk: 'snapshot to disk', ev_snapshot_read: 'snapshot read from disk', ev_snapshot_dropped: 'snapshot dropped', ev_snapshot_reduced: 'snapshot reduced',
  eventsOff: 'The step-by-step view needs the event log: set PLI_EVENTS=<file> (pli.env) and restart.', details: 'Details',
  out_failed: 'failed', out_refused: 'refused', out_cancelled: 'cancelled', loadS: 'load', nothingRunning: 'Nothing is running.',
  k_text: 'text', k_image: 'image', k_video: 'video', k_voice: 'voice', k_listen: 'listening',
});

Object.assign(I18N.en, {
  machine: 'Machine', free: 'free', perfCores: 'performance cores', effCores: 'efficiency cores',
  cpuHelp: 'Processor over the last 2 minutes. Performance cores do the work; efficiency cores run macOS and background tasks.',
  gpuHelp: 'GPU over the last 2 minutes.', textTokS: 'text tokens/s, read / written', fold: 'fold', movesMore: 'movements',
  k_router: 'router', voiceOf: 'voice', fromDisk: 'read from the disk', inMem: 'in memory', noLora: 'no LoRA', unloadedState: 'unloaded',
  pressureAside: 'General model set aside under memory pressure for', pressureSlice: 'text gets it back after',
  modelLoading: 'model loading', g_wait: 'waiting', g_read: 'reading', g_write: 'writing', g_compute: 'computing', running: 'Running',
  d_request: 'Request', d_excerpt: 'Start of the prompt', d_arrival: 'Arrival', d_end: 'End', d_duration: 'Duration', d_running: 'running',
  d_read: 'Tokens read', d_written: 'Tokens written', d_readSpeed: 'Reading', d_writeSpeed: 'Writing', d_step: 'Step', d_outcome: 'Outcome',
  d_ok: 'done', close: 'close', path: 'Requests', inMemory: 'Models',
});

const ICONS = {
  text: 'M4 6h16M4 11h16M4 16h10',
  image: 'M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4M15 9.5a1 1 0 1 0 0-.01',
  video: 'M3 6h13v12H3zM16 10l5-3v10l-5-3',
  voice: 'M5 10v4M9 7v10M13 4v16M17 8v8M21 11v2',
  listen: 'M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3zM5 11a7 7 0 0 0 14 0M12 18v3',
  load: 'M12 3v11M7 9l5 5 5-5M4 19h16',
  unload: 'M12 14V3M7 8l5-5 5 5M4 19h16',
  reload: 'M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7',
  aside: 'M8 5v14M16 5v14',
  snapshot: 'M4 7h4l2-3h4l2 3h4v12H4zM12 16.5a3.5 3.5 0 1 0 0-7 3.5 3.5 0 0 0 0 7',
  fail: 'M6 6l12 12M18 6L6 18',
  trash: 'M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13',
  other: 'M12 12h.01',
};
function icon(name, title) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24'); svg.setAttribute('class', 'ico'); svg.setAttribute('aria-hidden', title ? 'false' : 'true');
  if (title) { const tt = document.createElementNS(ns, 'title'); tt.textContent = title; svg.append(tt); }
  const p = document.createElementNS(ns, 'path'); p.setAttribute('d', ICONS[name] || ICONS.other); svg.append(p);
  return svg;
}
const KIND_OF_GENRE = { texte: 'text', image: 'image', video: 'video', voix: 'voice', transcription: 'listen', audio: 'voice' };
const STAGES = ['queue', 'load', 'read', 'write', 'done'];
const ms = (s) => { const d = new Date(s * 1000); return d.toLocaleTimeString(lang, { hour12: false }) + '.' + String(d.getMilliseconds()).padStart(3, '0'); };
const n = (v, u) => (v == null ? '-' : `${v}${u || ''}`);
const kilo = (v) => (v == null ? '-' : v >= 1000 ? (v / 1000).toFixed(1) + 'k' : String(v));

/* Inference view, PLI 6.1.2: the same view as r2d2's dashboard (Nicolas, 25/11/2026): machine tiles with 2 minutes of
   history, one card per model (unloaded ones dimmed, disk reads, LoRA, movements on one line that unfolds), requests
   as a stack of gauges (waiting: dashed border; reading: solid border and the background fills; writing or computing:
   light background, dark fill), finished requests in a grid below, details of a request on click. */
ICONS.router = 'M3 12h6M9 12l5-6h5M9 12l5 6h5M17 3l3 3-3 3M17 15l3 3-3 3';
const KIND_COLOR = { text: '#2F5BD3', image: '#2E8A5E', video: '#7A4BC2', voice: '#0E7C86', listen: '#0E7C86', router: '#5B6380',
  load: '#2E8A5E', unload: '#5B6380', reload: '#2F5BD3', snapshot: '#C2600F', aside: '#5B6380', fail: '#B3261E' };
const KIND_TINT = { text: ['#DCE5FB', '#9DB4F0'], image: ['#D7EFE5', '#8FD0B3'], video: ['#E9E1F7', '#B9A3E6'],
  voice: ['#D6F0F2', '#86CCD3'], listen: ['#D6F0F2', '#86CCD3'] };
const INF = { t: 0, cpu: [], gpu: [], openMoves: new Set(), openReqs: new Set(), speed: new Map() };
function kicon(kind, title) { const s = icon(kind, title); s.style.color = KIND_COLOR[kind] || ''; return s; }
const hhmmss = (s) => new Date(s * 1000).toLocaleTimeString(lang, { hour12: false });
function dur(s) {
  if (s == null) return '-';
  if (s < 60) return `${s < 10 ? Number(s).toFixed(1) : Math.round(s)} s`;
  const m = Math.floor(s / 60), r = Math.round(s % 60);
  return m < 60 ? `${m} min${r ? ' ' + String(r).padStart(2, '0') : ''}` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, '0')}`;
}
function rerenderInference() { if (S.tab === 'monitor') drawMonitor(document.getElementById('view')); }
function curve(values) {                         // 0 to 100 %, the last 2 minutes
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('class', 'curve'); svg.setAttribute('viewBox', '0 0 100 30'); svg.setAttribute('preserveAspectRatio', 'none');
  if (values.length > 1) {
    const pts = values.map((v, i) => `${((i / (values.length - 1)) * 100).toFixed(1)},${(30 - Math.min(100, v) * 0.28).toFixed(1)}`).join(' ');
    const line = document.createElementNS(ns, 'polyline'); line.setAttribute('points', pts); svg.append(line);
  }
  return svg;
}
function ring(used, total) {                     // memory in use, as a ring
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('class', 'ring'); svg.setAttribute('viewBox', '0 0 42 42'); svg.setAttribute('aria-hidden', 'true');
  const p = total ? Math.min(100, (100 * used) / total) : 0;
  [[100, 'var(--pico-muted-border-color)'], [p, 'var(--pico-primary)']].forEach(([pct, color]) => {
    const c = document.createElementNS(ns, 'circle');
    c.setAttribute('r', '15.915'); c.setAttribute('cx', '21'); c.setAttribute('cy', '21'); c.setAttribute('fill', 'none'); c.setAttribute('stroke-width', '7');
    c.setAttribute('stroke-dasharray', `${pct.toFixed(2)} ${(100 - pct).toFixed(2)}`); c.setAttribute('stroke-dashoffset', '25');
    c.style.stroke = color; svg.append(c);
  });
  return svg;
}
function tile(title, value, sub, extra, help) {
  return h('article', { class: 'tile', title: help || null }, h('small', {}, title), h('div', { class: 'big' }, value), extra || null, h('small', { class: 'mute' }, sub || ''));
}
function usersOf(res, act) {
  const who = (act || []).filter((a) => (a.ressource || '').includes(res) && !['repos', 'arrete', 'pret'].includes(a.fait)).map((a) => a.modele);
  return who.length ? `${t('usedBy')} ${who.join(', ')}` : t('noOne');
}
function drawTiles(s, a) {
  const x = (a && a.machine) || ((s && s.machine_live && s.machine_live.sample) || null);
  const act = (a && a.activity) || (s && s.activity) || [];
  const lv = (a && a.live) || (s && s.live) || {};
  if (x && a && a.time && a.time !== INF.t) {
    INF.t = a.time; INF.cpu.push(x.cpu_pct || 0); INF.gpu.push(x.gpu_pct || 0);
    if (INF.cpu.length > 120) { INF.cpu.shift(); INF.gpu.shift(); }
  }
  const mem = h('div', { class: 'tile-ring' }, ring(x ? x.ram_used || 0 : 0, x ? x.ram_total || 0 : 0),
    h('div', {}, h('small', {}, t('ramCard')), h('div', { class: 'big' }, x ? gib(Math.max(0, (x.ram_total || 0) - (x.ram_used || 0))) : '-'),
      h('small', { class: 'mute' }, x ? `${t('free')} / ${gib(x.ram_total || 0)} · ${t('swap')} ${gib(x.swap_used || 0)}` : '')));
  return h('div', { class: 'tiles' },
    tile(t('cpu'), x ? `${Math.round(x.cpu_pct)} %` : '-', x ? `${t('perfCores')} ${Math.round(x.pcpu_pct)} % · ${t('effCores')} ${Math.round(x.ecpu_pct)} %` : '', curve(INF.cpu), t('cpuHelp')),
    tile(t('gpu'), x ? `${Math.round(x.gpu_pct)} %` : '-', usersOf('GPU', act), curve(INF.gpu), t('gpuHelp')),
    tile(t('ane'), x ? (x.ane_active ? t('aneOn') : t('aneOff')) : '-', usersOf('ANE', act)),
    h('article', { class: 'tile' }, mem),
    tile(t('rw'), `${Math.round(lv.prefill_tokens_per_second || 0)} / ${Math.round(lv.decode_tokens_per_second || 0)}`, t('textTokS')));
}

/* models: one card each */
function moveItem(m) {
  return h('li', { title: ms(m.t) }, kicon(m.icon, t('ev_' + m.event)), h('span', { class: 'mono' }, hhmmss(m.t)),
    h('span', {}, t('ev_' + m.event) + (m.tokens ? ` · ${kilo(m.tokens)} tok` : '') + (m.gib ? ` · ${m.gib} GiB` : '') + (m.s != null ? ` · ${dur(m.s)}` : '')));
}
function modelCard(key, kind, kindLabel, name, loaded, state, detail, moves, off, marks) {
  const open = INF.openMoves.has(key);
  const busy = ['f_calcul', 'f_lecture', 'f_ecriture', 'f_chargement'].some((k) => state === t(k));
  const kids = [h('div', { class: 'who' }, kicon(kind, kindLabel), h('b', {}, name), h('small', { class: 'mute' }, kindLabel)),
    h('div', { class: 'loaded', title: loaded }, loaded), h('div', { class: 'mute' }, [state, detail].filter(Boolean).join(' · '))];
  if (marks && marks.length) kids.push(h('div', { class: 'marks' }, ...marks.map((x) => h('span', {}, x))));
  if (moves.length) {
    kids.push(h('ul', { class: 'moves' }, ...moves.slice(0, open ? 12 : 1).map(moveItem)));
    if (moves.length > 1) kids.push(h('button', { class: 'linkish', onclick: () => { if (open) INF.openMoves.delete(key); else INF.openMoves.add(key); rerenderInference(); } },
      open ? t('fold') : `+ ${moves.length - 1} ${t('movesMore')}`));
  }
  return h('article', { class: 'model' + (busy ? ' busy' : '') + (off ? ' off' : '') }, ...kids);
}
function drawModels(s, a) {
  const mv = a.movements || [];
  const act = a.activity || (s && s.activity) || [];
  const taken = new Set();
  const cards = [];
  ((a.models) || (s && s.models) || []).filter((m) => m.state === 'ready').forEach((m) => {
    const y = act.find((z) => z.modele === m.model) || {};
    const router = /aiguilleur|router/i.test(m.model);
    const mine = mv.filter((z) => z.model === m.model); mine.forEach((z) => taken.add(z));
    cards.push(modelCard(m.model, router ? 'router' : 'text', router ? t('k_router') : t('k_text'), m.model, (m.title || '').split(' (')[0] || m.model,
      t('f_' + (y.fait || 'pret')), y.ressource || '', mine));
  });
  Object.entries(a.gen || {}).forEach(([fam, g]) => {
    if (!g || g.etat === 'arrete' || !g.pid) return;
    const kind = fam === 'audio' ? (g.tache === 'transcription' ? 'listen' : 'voice') : fam;
    const loaded = [(g.modele_chemin || g.modele_reel || '').split('/').pop(), g.voix ? `${t('voiceOf')} ${g.voix}` : ''].filter(Boolean).join(' · ');
    const marks = [g.lecture_disque === true ? t('fromDisk') : g.lecture_disque === false ? t('inMem') : '',
      kind === 'image' || kind === 'video' ? (g.lora && g.lora.length ? 'LoRA ' + g.lora.map((l) => l.nom || l).join(', ') : t('noLora')) : ''].filter(Boolean);
    const mine = mv.filter((z) => z.model === fam); mine.forEach((z) => taken.add(z));
    cards.push(modelCard(fam, kind, t('k_' + kind), g.modele_reel || g.modele || fam, loaded || '-',
      t('f_' + ({ calcule: 'calcul', charge: 'chargement' }[g.etat] || g.etat)),
      (g.memoire_octets ? gib(g.memoire_octets) : '') + (g.etape && g.etape.total ? ` · ${g.etape.nom} ${g.etape.fait}/${g.etape.total}` : ''), mine, false, marks));
  });
  const rest = mv.filter((z) => !taken.has(z));
  const KIND_MV = { video: 'video', image: 'image', audio: 'voice', voix: 'voice', texte: 'text', text: 'text' };
  [...new Set(rest.map((z) => z.model))].forEach((name) => {
    const mine = rest.filter((z) => z.model === name);
    const kind = /aiguilleur|router/i.test(name) ? 'router' : KIND_MV[mine[0].kind] || 'text';
    const g = (a.gen || {})[name] || {};
    const since = mine.find((z) => z.icon === 'unload');
    cards.push(modelCard(name, kind, t('k_' + kind), g.modele_reel || name, (g.modele_chemin || g.modele_reel || '').split('/').pop() || '-',
      t('unloadedState'), since ? `${t('since')} ${hhmmss(since.t)}` : '', mine, true));
  });
  const p = a.pressure;
  const note = p && p.de_cote_pour && p.de_cote_pour.length
    ? h('p', { class: 'mute' }, `${t('pressureAside')} ${p.de_cote_pour.join(', ')} · ${t('pressureSlice')} ${dur(p.tranche_s)}`) : null;
  return [h('div', { class: 'models' }, ...(cards.length ? cards : [h('p', { class: 'mute' }, t('none'))])), note];
}

/* requests: a stack of gauges, then the finished ones */
function stageCol(r) { return { queue: 'queue', load: 'queue', read: 'read', write: 'write', compute: 'write', done: 'done' }[r.stage] || 'queue'; }
function secPerStep(r, now) {
  if (!r.step || !r.step.done) return null;
  const v = INF.speed.get(r.id);
  if (!v || r.step.done < v.n0 || v.name !== r.step.name) { INF.speed.set(r.id, { t0: now, n0: r.step.done, name: r.step.name }); return null; }
  return r.step.done > v.n0 ? (now - v.t0) / (r.step.done - v.n0) : null;
}
function toggleReq(id) { if (INF.openReqs.has(id)) INF.openReqs.delete(id); else INF.openReqs.add(id); rerenderInference(); }
function reqAttrs(r, cls) {
  const open = INF.openReqs.has(r.id);
  return { class: cls + (open ? ' open' : ''), role: 'button', tabindex: '0', 'aria-expanded': open ? 'true' : 'false',
    onclick: (ev) => { if (!ev.target.closest('button')) toggleReq(r.id); },
    onkeydown: (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); toggleReq(r.id); } } };
}
function gauge(r, a) {
  const kind = r.kind || 'text';
  const [light, dark] = KIND_TINT[kind] || KIND_TINT.text;
  const col = stageCol(r);
  let fill = 0, info = '';
  if (r.step && r.step.total) {
    fill = Math.round((100 * r.step.done) / r.step.total);
    const sps = secPerStep(r, a.time || Date.now() / 1000);
    info = `${r.step.name} ${r.step.done}/${r.step.total}` + (sps ? ` · ${Math.round(sps)} ${t('perStep')}` : '');
  } else if (col === 'write' && kind === 'text') { fill = 50; info = `${Math.round((a.live || {}).decode_tokens_per_second || 0)} tok/s`; }
  else if (col === 'read') { fill = 50; info = `${kilo(r.prompt)} tok` + (r.cached ? ` · ${kilo(r.cached)} ${t('cachedOf')}` : ''); }
  else info = (r.stage === 'load' ? t('modelLoading') + ' · ' : '') + dur(r.age_s);
  const label = { queue: t('g_wait'), read: t('g_read'), write: kind === 'text' ? t('g_write') : t('g_compute') }[col];
  const el = h('div', { ...reqAttrs(r, 'gauge g-' + col + (r.stage === 'load' ? ' g-loading' : '')), style: `background:${col === 'write' ? light : '#ffffff'};border-color:${dark}`,
    title: `${r.extrait || r.model || ''} · ${label} · ${info}` });
  if (col !== 'queue') el.append(h('i', { style: `width:${fill}%;background:${col === 'read' ? light : dark}` }));
  const canStop = r.family && r.stage !== 'queue' && S.session && S.session.can_write;
  el.append(h('span', { class: 'gauge-text' }, kicon(kind, t('k_' + kind)), h('b', {}, r.model || '?'), h('small', { class: 'stage' }, label),
    r.extrait ? h('span', { class: 'excerpt' }, r.extrait) : null, h('span', { class: 'ginfo mono' }, info),
    canStop ? h('button', { class: 'icon secondary outline', title: t('cancelReq'), 'aria-label': t('cancelReq'),
      onclick: () => guarded(async () => { await api('cancel', { family: r.family }); toast(t('cancelled')); }) }, icon('trash')) : null));
  return el;
}
function doneCard(r) {
  const kind = r.kind || 'text';
  let lines;
  if (r.ok === false) lines = [h('span', { class: 'bad' }, t('out_' + (r.outcome || 'failed')))];
  else if (kind === 'text') lines = [`${t('read')} ${kilo(r.prompt)} tok (${kilo(r.cached)} ${t('cachedOf')})`, `${t('written')} ${kilo(r.written)} tok · ${n(r.write_tok_s)} tok/s`];
  else lines = [[r.width ? `${r.width}x${r.height}` : '', r.steps ? `${r.steps} ${t('steps')}` : '', r.s_per_step ? `${r.s_per_step} ${t('perStep')}` : ''].filter(Boolean).join(' · ') || '-'];
  return h('div', reqAttrs(r, 'donecard'), h('b', {}, kicon(kind, t('k_' + kind)), ` ${r.model || '?'} · ${dur(r.wall_s)}`),
    r.extrait ? h('span', { class: 'excerpt' }, r.extrait) : null, ...lines.map((l) => (l.nodeType ? l : h('span', {}, l))));
}
function reqDetail(r) {
  const rows = [
    [t('d_request'), r.id], [t('origin'), r.source || r.origine_pli], [t('d_excerpt'), r.extrait], [t('model'), r.model + (r.task ? ` (${r.task})` : '')],
    [t('d_arrival'), r.start ? ms(r.start) : null], [t('d_end'), r.end ? ms(r.end) : null],
    [t('d_duration'), r.wall_s != null ? dur(r.wall_s) : r.age_s != null ? `${dur(r.age_s)} (${t('d_running')})` : null],
    [t('d_read'), r.prompt != null ? `${r.prompt}` + (r.cached != null ? ` (${r.cached} ${t('cachedOf')})` : '') : null],
    [t('d_written'), r.written], [t('d_readSpeed'), r.read_tok_s != null ? `${r.read_tok_s} tok/s` : null], [t('d_writeSpeed'), r.write_tok_s != null ? `${r.write_tok_s} tok/s` : null],
    [t('firstToken'), r.first_token_s != null ? `${r.first_token_s} s` : null], [t('waiting'), r.waiting_reason], [t('loadS'), r.load_s != null ? `${r.load_s} s` : null],
    [t('d_step'), r.step ? `${r.step.name} ${r.step.done}/${r.step.total ?? '?'}` : null], [t('k_image'), r.width ? `${r.width} x ${r.height}` : null],
    [t('steps'), r.steps], [t('perStep'), r.s_per_step], ['LoRA', r.lora && r.lora.length ? r.lora.join(', ') : null],
    [t('d_outcome'), r.stage === 'done' ? (r.ok === false ? t('out_' + (r.outcome || 'failed')) : t('d_ok')) : t('d_running')],
  ].filter(([, v]) => v != null && v !== '');
  return h('article', { class: 'reqdetail' }, h('div', { class: 'row' }, kicon(r.kind || 'text'), h('b', {}, r.model || '?'),
    h('button', { class: 'linkish', onclick: () => toggleReq(r.id) }, t('close'))),
    h('dl', {}, ...rows.flatMap(([k, v]) => [h('dt', {}, k), h('dd', {}, String(v))])));
}
function drawPath(a) {
  const rs = a.requests || [];
  const order = { write: 0, read: 1, queue: 2 };
  const running = rs.filter((r) => stageCol(r) !== 'done').sort((x, y) => order[stageCol(x)] - order[stageCol(y)] || x.start - y.start);
  const done = rs.filter((r) => stageCol(r) === 'done');
  const legend = h('span', { class: 'legend' }, h('i', { class: 'l-wait' }), t('g_wait'), h('i', { class: 'l-read' }), t('g_read'), h('i', { class: 'l-write' }), `${t('g_write')} / ${t('g_compute')}`);
  const open = rs.filter((r) => INF.openReqs.has(r.id));
  return [h('article', { class: 'path' }, h('p', { class: 'coltitle' }, `${t('running')}${running.length ? ' · ' + running.length : ''}`, legend),
    ...(running.length ? running.map((r) => gauge(r, a)) : [h('p', { class: 'mute' }, t('nothingRunning'))])),
  ...open.map(reqDetail),
  h('article', { class: 'path' }, h('p', { class: 'coltitle' }, `${t('st_done')}${done.length ? ' · ' + done.length : ''}`),
    h('div', { class: 'donegrid' }, ...(done.length ? done.map(doneCard) : [h('p', { class: 'mute' }, t('none'))])))];
}
function drawInference(el) {
  const s = S.state, a = S.activity || { requests: [], movements: [] };
  const parts = [h('small', { class: 'sectitle' }, t('machine')), drawTiles(s, a),
    h('small', { class: 'sectitle' }, t('inMemory')), ...drawModels(s, a),
    h('small', { class: 'sectitle' }, t('path')), ...drawPath(a)];
  if (S.activity && S.activity.events_on === false) parts.push(h('p', { class: 'mute' }, t('eventsOff')));
  const det = h('details', { class: 'more' }, h('summary', {}, t('details')));
  const inner = h('div', {}); det.append(inner);
  if (S.detailsOpen) det.open = true;
  det.addEventListener('toggle', () => { S.detailsOpen = det.open; if (det.open) drawMonitorDetails(inner); });
  const y = window.scrollY;
  el.replaceChildren(...parts.filter(Boolean), det);
  window.scrollTo(0, y);
  if (det.open) drawMonitorDetails(inner);
}

/* ---------- monitor ---------- */
function spark(values) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('class', 'spark'); svg.setAttribute('viewBox', '0 0 120 40'); svg.setAttribute('preserveAspectRatio', 'none');
  const max = Math.max(1, ...values);
  const pts = values.map((v, i) => `${(i / Math.max(1, values.length - 1)) * 120},${38 - (v / max) * 36}`).join(' ');
  const line = document.createElementNS(ns, 'polyline'); line.setAttribute('points', pts); svg.append(line);
  return svg;
}
function bar(label, value, total, cls) {
  const pct = total ? Math.min(100, (value / total) * 100) : 0;
  return h('div', {}, h('div', { class: 'row' }, h('span', {}, label), h('span', { class: 'mute mono' }, gib(value))), h('div', { class: 'bar' }, h('i', { class: cls || '', style: `width:${pct}%` })));
}
function drawMonitor(el) { drawInference(el); }
function drawMonitorDetails(el) {
  const s = S.state;
  if (!s) { el.replaceChildren(S.superviseMin ? superviseCard(S.superviseMin, true) : h('p', { class: 'mute' }, '...')); return; }
  const m = s.memory || {}, lv = s.live || {}, q = (s.queue && s.queue.by_state) || {};
  const total = (m.mlx_budget || m.budget || (s.machine && s.machine.budget_gib * 1073741824)) || 0;
  const cards = h('div', { class: 'grid' },
    h('article', { class: 'card' }, h('h2', {}, t('model')), h('div', { class: 'big' }, (s.model && s.model.name) || '-'),
      h('div', { class: 'mute' }, 'context ' + ((s.model && s.model.context_window) || '-') + ' | batch ' + ((s.model && s.model.max_batch_size) || '-') + (s.model && s.model.warming ? ' | warming' : '')),
      s.model && s.model.checkpoint ? h('details', {}, h('summary', { class: 'mute' }, 'checkpoint'), h('pre', { class: 'mono' }, JSON.stringify(s.model.checkpoint, null, 1))) : null),
    h('article', { class: 'card' }, h('h2', {}, t('memory')),
      m.active != null ? [bar(t('active'), m.active, total), bar(t('cache'), m.cache || 0, total, 'cache'), h('div', { class: 'mute mono' }, `${t('peak')} ${gib(m.peak || 0)} | ${t('budget')} ${total ? gib(total) : '-'}` + (m.footprint ? ' | process ' + gib(m.footprint) : ''))] : h('span', { class: 'mute' }, t('none')),
      s.machine && s.machine.ram_gib ? h('div', { class: 'mute mono' }, `${t('ram')} ${s.machine.ram_gib} GiB`) : null),
    h('article', { class: 'card' }, h('h2', {}, t('throughput')),
      h('div', { class: 'big' }, `${lv.decode_tokens_per_second ?? 0} tok/s`), h('div', { class: 'mute' }, `prefill ${lv.prefill_tokens_per_second ?? 0} tok/s`), spark(S.hist)),
    h('article', { class: 'card' }, h('h2', {}, t('queue')),
      h('div', {}, `${q.decoding || 0} ${t('decoding')} | ${q.prefilling || 0} ${t('prefilling')} | ${q.waiting || 0} ${t('waiting')}`),
      h('div', { class: 'mute' }, Object.entries((s.queue && s.queue.by_level) || {}).map(([k, v]) => `${t('level')} ${k}: ${v}`).join(' | ') || t('none'))));
  const reqs = s.requests || [];
  const reqTable = reqs.length ? h('table', {}, h('tr', {}, ...['state', 'level', 'origin', 'excerpt', 'tokens', 'age'].map((k) => h('th', {}, t(k)))),
    ...reqs.map((r) => h('tr', {}, h('td', {}, t(r.state)), h('td', {}, r.level ?? ''), h('td', {}, r.origine || ''), h('td', {}, r.extrait || ''),
      h('td', { class: 'mono' }, `${r.prefilled_tokens}/${r.prompt_tokens}` + (r.state === 'decoding' ? ` +${r.generated_tokens}` : '')), h('td', {}, r.age_s)))) : h('p', { class: 'mute' }, t('none'));
  const hist = s.history || [];
  const histTable = hist.length ? h('table', {}, h('tr', {}, h('th', {}, t('time')), h('th', {}, t('origin')), h('th', {}, t('excerpt'))),
    ...hist.slice(0, 15).map((r) => h('tr', {}, h('td', { class: 'mono' }, clock(r.t)), h('td', {}, r.origine), h('td', {}, r.extrait)))) : h('p', { class: 'mute' }, t('none'));
  const out = [cards, h('article', { class: 'card' }, h('h2', {}, t('requests')), reqTable), h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, t('history')), histTable)];
  if (s.gen && Object.keys(s.gen).length) {
    out.push(h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, t('gen')), h('table', {}, ...Object.entries(s.gen).map(([n, g]) =>
      h('tr', {}, h('td', {}, n), h('td', {}, g.etat), h('td', { class: 'mono' }, g.memoire_octets ? gib(g.memoire_octets) : ''), h('td', {}, g.modele || ''))))));
  }
  if (s.models && s.models.length) {
    out.unshift(h('article', { class: 'card', style: 'margin-bottom:14px' }, h('h2', {}, t('models')),
      s.child_answers === false ? h('p', { class: 'bad' }, t('childDown')) : null,
      h('table', {}, ...s.models.map((m) => h('tr', {}, h('td', {}, h('b', {}, m.model), m.main ? ' (' + t('mainModel') + ')' : ''),
        h('td', {}, t('st_' + m.state) || m.state), h('td', { class: 'mono' }, t('port') + ' ' + (m.port ?? '-')),
        h('td', { class: 'mute' }, m.title || ''))))));
  }
  const ml = s.machine_live;
  if (ml) {
    const x = ml.sample;
    out.unshift(h('article', { class: 'card', style: 'margin-bottom:14px' }, h('h2', {}, t('machineLive')),
      !ml.available ? h('p', { class: 'mute' }, t('noMacmon') + (ml.how || '')) : !x ? h('p', { class: 'mute' }, '...') :
        h('div', { class: 'mono' }, `CPU ${x.cpu_pct} % (P ${x.pcpu_pct} | E ${x.ecpu_pct}) ${x.cpu_w} W | GPU ${x.gpu_pct} % ${x.gpu_w} W | ANE ${x.ane_w} W${x.ane_active ? ' *' : ''} | ${x.all_w} W (system ${x.sys_w} W) | RAM ${gib(x.ram_used || 0)} / ${gib(x.ram_total || 0)} | swap ${gib(x.swap_used || 0)} | ${x.cpu_c} / ${x.gpu_c} C`)));
  }
  if (s.activity && s.activity.length) {
    out.push(h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, t('activity')),
      h('table', {}, h('tr', {}, ...['model', 'kind', 'doing', 'resource'].map((k) => h('th', {}, t(k)))),
        ...s.activity.map((a) => h('tr', {}, h('td', {}, a.modele), h('td', {}, t('g_' + a.genre) || a.genre),
          h('td', {}, (t('f_' + a.fait) || a.fait) + (a.etape && a.etape.total ? ` ${a.etape.fait}/${a.etape.total}` : '') + (a.attente ? ` (+${a.attente} ${t('waiting')})` : '')),
          h('td', { class: 'mono' }, a.ressource))))));
  }
  if (s.movements && s.movements.length) {
    out.push(h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, t('movements')),
      h('table', {}, h('tr', {}, ...['time', 'model', 'event', 'duration'].map((k) => h('th', {}, t(k)))),
        ...s.movements.slice(0, 20).map((m) => h('tr', {}, h('td', { class: 'mono' }, clock(m.t)), h('td', {}, m.modele),
          h('td', {}, t('e_' + m.evenement) || m.evenement),
          h('td', { class: 'mono' }, m.duree_s != null ? `${m.duree_s} s` : m.absent_s != null ? `${m.absent_s} s` : ''))))));
  }
  if (s.supervise || S.superviseMin) out.unshift(superviseCard(s.supervise || S.superviseMin, !s.supervise));
  el.replaceChildren(...out);
}
function superviseCard(sv, minimal) {
  const niveaux = {};
  (sv.file || []).forEach((r) => { const k = String(r.niveau); niveaux[k] = niveaux[k] || { n: 0, max: 0 }; niveaux[k].n++; niveaux[k].max = Math.max(niveaux[k].max, r.attente_s || 0); });
  const parNiveau = Object.keys(niveaux).sort().map((k) => `${t('level')} ${k}: ${niveaux[k].n} (${t('maxwait')} ${niveaux[k].max} s)`).join(' | ');
  const rows = (sv.file || []).length ? h('table', {}, h('tr', {}, h('th', {}, t('level')), h('th', {}, t('age')), h('th', {}, t('origin'))),
    ...sv.file.map((r) => h('tr', {}, h('td', {}, r.niveau), h('td', {}, r.attente_s), h('td', {}, r.origine || r.route || '')))) : null;
  return h('article', { class: 'card', style: 'margin-bottom:14px' }, h('h2', {}, t('supervise')),
    S.down ? h('p', { class: 'bad' }, t('downNote')) : null,
    h('div', { class: 'big' }, t('sup_' + sv.etat) || sv.etat),
    h('div', { class: 'mute' }, `${t('since')} ${sv.depuis ? clock(sv.depuis) : '-'} | ${t('active')} ${sv.actifs ?? 0} | ${t('waiting')} ${sv.en_attente ?? 0} | ${t('setAside')} ${sv.mises_de_cote ?? 0} | ${t('resumed')} ${sv.reprises ?? 0}`),
    sv.en_attente ? h('div', {}, h('b', {}, t('queueByLevel') + ': '), parNiveau || String(sv.en_attente)) : null, rows);
}
async function poll() {
  try {
    const [st, ac] = await Promise.all([api('state', undefined, 4000),
      S.tab === 'monitor' ? api('activity', undefined, 4000).catch(() => null) : Promise.resolve(null)]);
    S.state = st; if (ac) S.activity = ac;
    S.down = false; S.superviseMin = null; if (S.state.supervised) S.supervised = true;
    S.hist.push((S.state.live && S.state.live.decode_tokens_per_second) || 0);
    if (S.hist.length > 90) S.hist.shift();
    document.getElementById('version').textContent = S.state.version || '';
  } catch (e) {
    if (e.status === 401 || e.status === 403) return;
    if (!S.supervised) return;                                  // the next tick tries again
    S.down = true; S.state = null;                              // the model is set aside or loading: ask the supervisor
    try { S.superviseMin = (await api('supervise', undefined, 3000)).general_etat; } catch (e2) { return; }
  }
  if (S.tab === 'monitor' && !S.wizard && S.session && S.session.can_read) drawMonitor(document.getElementById('view'));
}

/* ---------- pending changes ---------- */
function setPending(key, value) { S.pending[key] = value; drawPendingBar(); }
function drawPendingBar() {
  let bar = document.getElementById('pendingbar');
  const n = Object.keys(S.pending).length;
  if (!n) { if (bar) bar.remove(); return; }
  if (!bar) { bar = h('div', { class: 'pending', id: 'pendingbar' }); document.getElementById('view').append(bar); }
  const canWrite = S.session && S.session.can_write;
  bar.replaceChildren(h('span', {}, `${n} ${t('pending')}`),
    h('button', { class: 'primary', disabled: !canWrite, onclick: savePending }, t('save')),
    h('button', { class: 'secondary outline', onclick: () => { S.pending = {}; render(); } }, t('discard')));
}
async function savePending() {
  const r = await guarded(() => api('settings', { set: S.pending }));
  if (r) { report(r); S.pending = {}; await loadSettings(); render(); }
}
async function loadSettings() { S.settings = await api('settings'); }

/* ---------- live settings ---------- */
// PLI 6.1.1 (Nicolas, 25/11 0 h 57): every setting has a small (i) whose tooltip (Pico data-tooltip) explains it
function info(text) {
  if (!text) return null;
  return h('span', { class: 'info', 'data-tooltip': text, 'data-placement': 'right', tabindex: '0', role: 'note', 'aria-label': text }, 'i');
}
function helpOf(key) { const x = S.schema && S.schema.settings && S.schema.settings.find((y) => y.key === key); return x ? x.help : ''; }
function numberField(key, label, step) {
  const cur = S.settings.values[key];
  const inp = h('input', { type: 'number', step: step || 'any', value: cur ?? '', placeholder: t('unset'), 'data-key': key });
  inp.addEventListener('input', () => setPending(key, inp.value === '' ? null : Number(inp.value)));
  return h('div', { class: 'row' }, h('label', { style: 'min-width:200px' }, label, info(helpOf(key)), h('span', { class: 'badge live' }, t('badgeLive'))), inp);
}
function drawLive(el) {
  const p = S.settings.priority, rows = Object.entries(p.clients || {}).sort();
  const draft = S.prioDraft || (S.prioDraft = { clients: { ...p.clients }, level1_max: p.level1_max });
  const known = (p.known_clients || []).filter((c) => !(c.toLowerCase() in draft.clients));
  const tbl = h('table', {}, h('tr', {}, h('th', {}, t('client')), h('th', {}, t('level')), h('th', {})),
    ...Object.entries(draft.clients).sort().map(([c, lvl]) => h('tr', {}, h('td', {}, c),
      h('td', {}, h('select', { onchange: (e) => { draft.clients[c] = Number(e.target.value); } }, ...[1, 2, 3].map((n) => h('option', { value: n, selected: n === lvl }, n)))),
      h('td', {}, h('button', { class: 'secondary outline', onclick: () => { delete draft.clients[c]; render(); } }, t('remove'))))));
  const label = h('input', { type: 'text', list: 'knownclients', placeholder: t('client') });
  const lvlSel = h('select', {}, ...[1, 2, 3].map((n) => h('option', { value: n, selected: n === p.default }, n)));
  const l1 = h('input', { type: 'number', min: 1, max: 8, value: draft.level1_max ?? '', style: 'width:80px' });
  l1.addEventListener('input', () => { draft.level1_max = l1.value === '' ? null : Number(l1.value); });
  el.replaceChildren(
    h('article', { class: 'card' }, h('h2', {}, t('sampling')), h('p', { class: 'mute' }, t('samplingHelp')),
      numberField('modele.temperature', 'temperature', 0.05), numberField('modele.top_p', 'top_p', 0.01), numberField('modele.top_k', 'top_k', 1),
      numberField('modele.min_p', 'min_p', 0.01), numberField('modele.max_tokens', t('maxtokens'), 1),
      h('div', { class: 'mute mono' }, JSON.stringify(S.settings.effective))),
    h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, t('priorities')), h('p', { class: 'mute' }, t('prioHelp')), tbl,
      h('datalist', { id: 'knownclients' }, ...known.map((c) => h('option', { value: c }))),
      h('div', { class: 'row' }, label, lvlSel, h('button', { class: 'secondary outline', onclick: () => { const c = label.value.trim().toLowerCase(); if (c) { draft.clients[c] = Number(lvlSel.value); render(); } } }, t('add'))),
      h('div', { class: 'row' }, h('label', {}, t('level1max')), l1),
      h('div', { class: 'row' }, h('button', { class: 'primary', disabled: !(S.session && S.session.can_write), onclick: async () => {
        const body = { clients: draft.clients }; if (draft.level1_max != null) body.level1_max = draft.level1_max;
        const r = await guarded(() => api('priority', body));
        if (r) { report(r); S.prioDraft = null; await loadSettings(); render(); }
      } }, t('save')))));
  drawPendingBar();
}

/* ---------- all settings ---------- */
function inputFor(s) {
  const cur = S.pending[s.key] !== undefined ? S.pending[s.key] : S.settings.values[s.key];
  const send = (v) => setPending(s.key, v);
  if (s.type === 'drapeau') {
    const sel = h('select', {}, h('option', { value: '' }, t('unset')), h('option', { value: 'true' }, t('on')), h('option', { value: 'false' }, t('off')));
    sel.value = cur === true ? 'true' : cur === false ? 'false' : '';
    sel.addEventListener('change', () => send(sel.value === '' ? null : sel.value === 'true'));
    return sel;
  }
  if (s.type === 'choix' && s.choices.length) {
    const sel = h('select', {}, h('option', { value: '' }, t('unset')), ...s.choices.map((c) => h('option', { value: c }, c)));
    sel.value = cur == null ? '' : String(cur);
    sel.addEventListener('change', () => send(sel.value === '' ? null : sel.value));
    return sel;
  }
  const num = s.type === 'entier' || s.type === 'reel';
  const inp = h('input', { type: s.secret ? 'password' : num ? 'number' : 'text', step: s.type === 'reel' ? 'any' : null, autocomplete: 'off',
    value: Array.isArray(cur) ? cur.join(',') : cur ?? '', placeholder: s.default != null && s.default !== '' ? `${t('defaultIs')}: ${JSON.stringify(s.default)}` : t('unset') });
  inp.addEventListener('input', () => {
    if (inp.value === '') return send(null);
    send(s.type === 'liste' ? inp.value.split(',').map((x) => x.trim()).filter(Boolean) : num ? Number(inp.value) : inp.value);
  });
  return inp;
}
async function drawSettings(el) {
  if (!S.schema) S.schema = await api('schema');
  const f = S.filter;
  const q = f.q.trim().toLowerCase();
  const rows = S.schema.settings.filter((s) => (f.obsolete || s.status !== 'obsolete') && (!f.fam || s.family === f.fam)
    && (!q || s.key.toLowerCase().includes(q) || s.help.toLowerCase().includes(q)));
  const search = h('input', { type: 'text', placeholder: t('filterSettings'), value: f.q });
  search.addEventListener('input', () => { f.q = search.value; clearTimeout(S.dt); S.dt = setTimeout(() => { drawSettings(el).then(() => { const n = el.querySelector('input[type=text]'); n && n.focus(); }); }, 200); });
  const fam = h('select', { onchange: (e) => { f.fam = e.target.value; drawSettings(el); } }, h('option', { value: '' }, t('all')), ...S.schema.families.map((x) => h('option', { value: x, selected: x === f.fam }, famName(x))));
  const obs = h('input', { type: 'checkbox', checked: f.obsolete, onchange: (e) => { f.obsolete = e.target.checked; drawSettings(el); } });
  const list = rows.slice(0, 120).map((s) => h('div', { class: 'setting' },
    h('div', {}, h('b', {}, s.key), info(s.help), s.hot ? h('span', { class: 'badge live' }, t('badgeLive')) : h('span', { class: 'badge restart' }, t('badgeRestart')),
      s.checkpoint_key ? h('span', { class: 'badge key', title: t('ckey') }, t('badgeKey')) : null),
    h('div', {}, inputFor(s))));
  el.replaceChildren(h('article', { class: 'card' }, h('div', { class: 'row' }, search, h('label', {}, t('family') + ' '), fam, h('label', {}, obs, ' ' + t('showObsolete')),
    h('span', { class: 'mute' }, `${rows.length}`)), ...list, rows.length > 120 ? h('p', { class: 'mute' }, '...') : null));
  drawPendingBar();
}

/* ---------- caches ---------- */
function fmtBytes(n, kind) { return n == null ? t('unknown') : kind === 'count' ? String(n) : gib(n); }
async function drawCaches(el) {
  if (!S.schema) S.schema = await api('schema');
  const data = await api('caches');
  const byKey = Object.fromEntries(S.schema.settings.map((s) => [s.key, s]));
  const rows = data.caches.map((c) => {
    const pct = c.limit_bytes && c.used_bytes != null ? Math.min(100, (c.used_bytes / c.limit_bytes) * 100) : 0;
    const s = c.setting && byKey[c.setting];
    return h('div', { class: 'setting' },
      h('div', {}, h('b', {}, c.label), h('div', { class: 'help' }, [c.path, c.note].filter(Boolean).join(' | ')), s ? h('div', { class: 'help mono' }, `${t('setting')}: ${s.key}`) : null),
      h('div', {}, h('div', { class: 'mono' }, `${t('used')}: ${fmtBytes(c.used_bytes, c.kind)} | ${t('limit')}: ${fmtBytes(c.limit_bytes, c.kind)}`),
        c.limit_bytes ? h('div', { class: 'bar' }, h('i', { style: `width:${pct}%` })) : null, s ? inputFor(s) : null));
  });
  el.replaceChildren(h('article', { class: 'card' }, h('p', { class: 'mute' }, t('cacheHelp')), ...rows));
  drawPendingBar();
}

/* ---------- light prompting: nothing is stored, the results live in this tab ---------- */
// PLI 7.6.4: the families of the settings in English (their keys stay until the settings themselves are renamed)
const FAMILIES_EN = { modele: 'model', brouillons: 'drafts', cache: 'cache', memoire: 'memory', parallele: 'parallel',
  lecture: 'prompt reading', attention: 'attention', arbres: 'draft trees', ane: 'Neural Engine', gen: 'generation',
  'gen.voix': 'generation: voice', 'gen.image': 'generation: image', 'gen.video': 'generation: video', 'gen.lora': 'generation: LoRA',
  taches: 'tasks', reseau: 'network', journal: 'log', expert: 'expert' };
function famName(x) { return FAMILIES_EN[x] || x; }
function tryHeaders(level, key, json) {
  const hd = { 'X-PLI-Source': 'web-ui', 'X-PLI-Priority': String(level) };
  if (json) hd['Content-Type'] = 'application/json';
  if (key) hd.Authorization = 'Bearer ' + key;
  else if (S.session && S.session.csrf) hd['X-PLI-CSRF'] = S.session.csrf;   // PLI 7.6.4: the admin session, no key typed
  return hd;
}
async function drawTry(el) {
  if (!S.state) await poll();
  const ta = h('textarea', { rows: 4, style: 'width:100%', placeholder: t('prompt'), 'aria-label': t('prompt') });
  const lvl = h('select', {}, ...[1, 2, 3].map((n) => h('option', { value: n, selected: n === 2 }, n)));
  // PLI 6.2: the canvas of an image is the request's choice (the engine never forces a mode)
  const canvas = h('select', { title: t('canvas') }, h('option', { value: '' }, t('canvasDefault')),
    h('option', { value: 'forcerendersize' }, t('canvasNative')), h('option', { value: '2048x2048' }, '2048 × 2048'));
  const key = { value: '' };                         // PLI 7.6.4 (Nicolas): no API key typed here, the admin session is used
  const out = h('article', { class: 'card', style: 'margin-top:14px' }), pre = h('pre', { class: 'mono', style: 'white-space:pre-wrap' });
  let ctl = null;
  const show = (...kids) => out.replaceChildren(h('h2', {}, t('answer')), ...kids);
  const stop = h('button', { class: 'secondary outline', hidden: true, onclick: () => ctl && ctl.abort() }, t('stop'));
  const fail = async (r) => { const d = await r.json().catch(() => ({})); show(h('p', { class: 'bad' }, r.status === 404 ? t('notAvail') : ((d.error && d.error.message) || r.statusText))); };
  const chat = async () => {
    ctl = new AbortController(); stop.hidden = false; pre.textContent = ''; show(pre);
    try {
      const r = await fetch('/v1/chat/completions', { method: 'POST', signal: ctl.signal, headers: tryHeaders(lvl.value, key.value, true),
        body: JSON.stringify({ model: (S.state && S.state.model && S.state.model.name) || "default", stream: true, messages: [{ role: 'user', content: ta.value }] }) });
      if (!r.ok) return fail(r);
      const rd = r.body.getReader(), dec = new TextDecoder(); let buf = '';
      for (;;) {
        const { value, done } = await rd.read(); if (done) break;
        buf += dec.decode(value, { stream: true });
        let i; while ((i = buf.indexOf('\n\n')) >= 0) {
          const line = buf.slice(0, i).trim(); buf = buf.slice(i + 2);
          if (!line.startsWith('data:') || line.includes('[DONE]')) continue;
          try { const d = JSON.parse(line.slice(5)); const dl = d.choices && d.choices[0] && d.choices[0].delta; if (dl && dl.content) pre.textContent += dl.content; if (d.error) pre.textContent += '\n' + d.error.message; } catch (e) { /* a partial line */ }
        }
      }
    } catch (e) { if (e.name !== 'AbortError') show(h('p', { class: 'bad' }, e.message)); } finally { stop.hidden = true; }
  };
  const media = async (path, body, kind) => {
    show(h('p', { class: 'mute' }, '...'));
    const r = await fetch(path, { method: 'POST', headers: tryHeaders(lvl.value, key.value, true), body: JSON.stringify(body) });
    if (!r.ok) return fail(r);
    if (S.tryOut) URL.revokeObjectURL(S.tryOut);
    if (kind === 'image') {
      const d = await r.json(), it = d.data && d.data[0];
      const src = it && it.b64_json ? 'data:image/png;base64,' + it.b64_json : it && it.url;
      show(src ? h('img', { src, style: 'max-width:100%' }) : h('p', { class: 'bad' }, JSON.stringify(d).slice(0, 300)));
    } else {
      const blob = await r.blob(); S.tryOut = URL.createObjectURL(blob); show(h('audio', { controls: true, src: S.tryOut }));
    }
  };
  // PLI 7.6.4 (Nicolas 28/11: « un champ texte + un send ») : the text and Send, answered by the main model; image,
  // voice and priority folded below
  ta.addEventListener('keydown', (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) chat(); });
  const locked = !(S.session && S.session.can_write);
  const plus = h('details', {}, h('summary', {}, t('tryMore')),
    h('div', { class: 'row' }, h('label', {}, t('priorityLvl') + ' '), lvl,
      h('button', { class: 'secondary outline', onclick: () => media('/v1/images/generations', Object.assign({ prompt: ta.value, n: 1 }, canvas.value ? { canvas: canvas.value } : {}), 'image') }, t('image')),
      h('label', {}, t('canvas') + ' '), canvas,
      h('button', { class: 'secondary outline', onclick: () => media('/v1/audio/speech', { input: ta.value }, 'voice') }, t('voice'))));
  el.replaceChildren(h('article', { class: 'card' }, locked ? h('p', { class: 'bad' }, t('tryLocked')) : null, ta,
    h('div', { class: 'row' }, h('button', { class: 'primary', onclick: chat, disabled: locked }, t('chat')), stop,
      h('span', { class: 'mute' }, t('tryModel') + ' ' + ((S.state && S.state.model && S.state.model.name) || '-'))), plus), out);
}

/* ---------- connection ---------- */
async function copyText(text) { try { await navigator.clipboard.writeText(text); toast(t('copied')); } catch (e) { toast(text, false); } }
async function drawConnection(el) {
  let c;
  try { c = await api('connection'); } catch (e) { el.replaceChildren(h('article', { class: 'card' }, h('p', { class: 'mute' }, t('needUnlock')))); return drawTokenCard(el, true); }
  let shown = false;
  const keyText = h('span', { class: 'mono' }), render1 = () => { keyText.textContent = shown ? c.key || '' : '\u2022\u2022\u2022\u2022\u2022\u2022\u2022\u2022'; };
  render1();
  const snip = c.snippets.map((s) => {
    const pre = h('pre', { class: 'mono' });
    const draw = () => { pre.textContent = s.text.split(c.placeholder).join(shown ? c.key || '' : '\u2022\u2022\u2022\u2022\u2022\u2022\u2022\u2022'); };
    draw(); S.redraw.push(draw);
    return h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, s.title, s.confirmed ? null : h('span', { class: 'badge restart' }, t('unconfirmed'))),
      pre, h('button', { class: 'secondary outline', onclick: () => copyText(s.text.split(c.placeholder).join(c.key || '')) }, t('copy')));
  });
  S.redraw = [render1, ...S.redraw];
  const note = c.key_source === 'file' ? h('p', { class: 'mute' }, t('keyFromFile')) : null;
  const keyInp = h('input', { type: 'password', placeholder: t('keyStore'), autocomplete: 'off' });
  const reveal = h('button', { class: 'secondary outline', onclick: (e) => { shown = !shown; e.target.textContent = shown ? t('hide') : t('show'); S.redraw.forEach((f) => f()); } }, t('show'));
  el.replaceChildren(h('article', { class: 'card' }, h('div', { class: 'row' }, h('b', {}, t('address') + ':'), h('span', { class: 'mono' }, c.base), h('button', { class: 'secondary outline', onclick: () => copyText(c.base) }, t('copy'))),
    h('div', { class: 'row' }, h('b', {}, t('key') + ':'), keyText, reveal, h('button', { class: 'secondary outline', onclick: () => copyText(c.key || '') }, t('copy'))),
    note,
    c.key_required ? h('div', {}, h('p', { class: 'mute' }, t('keyStoreHelp')), h('div', { class: 'row' }, keyInp, h('button', { class: 'primary', onclick: async () => { const r = await guarded(() => api('connection', { key: keyInp.value || null })); if (r) { toast(t('saved')); render(); } } }, t('save'))))
      : h('p', { class: 'mute' }, t('keyNotNeeded'))), ...snip);
  drawTokenCard(el, false);
}
function drawTokenCard(el, locked) {
  const o = h('input', { type: 'password', placeholder: t('oldToken'), autocomplete: 'current-password' });
  const n = h('input', { type: 'password', placeholder: t('newToken'), autocomplete: 'new-password' });
  el.append(h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, t('adminToken')),
    h('div', { class: 'row' }, o, n, h('button', { class: 'primary', disabled: !(S.session && S.session.can_write), onclick: async () => {
      const r = await guarded(() => api('token', { old: o.value, new: n.value }));
      if (r) { toast(t('tokenChanged')); S.session = await api('session'); render(); }
    } }, t('change')))));
}

/* ---------- backups, guards ---------- */
async function drawBackups(el) {
  const data = await api('backups');
  const can = S.session && S.session.can_write;
  el.replaceChildren(h('article', { class: 'card' }, h('p', { class: 'mute' }, t('backupsHelp') + ' ' + t('where') + ' ' + S.settings.file),
    data.backups.length ? h('table', {}, h('tr', {}, h('th', {}, t('when')), h('th', {}, t('why')), h('th', {}, t('file')), h('th', {})),
      ...data.backups.map((b) => h('tr', {}, h('td', {}, b.date.replace('T', ' ')), h('td', {}, b.raison), h('td', { class: 'mono' }, b.nom),
        h('td', {}, h('button', { class: 'secondary outline', disabled: !can, onclick: async () => { const r = await guarded(() => api('restore', { name: b.nom })); if (r) { toast(t('restored')); await loadSettings(); render(); } } }, t('restore')))))) : h('p', { class: 'mute' }, t('none'))));
}
async function drawGuards(el) {
  const g = await api('guards');
  el.replaceChildren(h('article', { class: 'card' }, h('h2', {}, t('guardsTitle')),
    h('p', {}, h('b', {}, t('minors') + ': '), h('span', { class: 'ok' }, t('always'))),
    h('p', {}, h('b', {}, t('persons') + ': '), h('span', { class: 'ok' }, t('persOn')), h('span', { class: 'mute' }, ` (${t('namesList')}: ${g.persons.names_list ? t('on') : t('off')}, ${t('secondOpinion')}: ${g.persons.second_opinion ? t('on') : t('off')})`)),
    g.generation_enabled ? null : h('p', { class: 'mute' }, t('genOff'))));
}

/* ---------- PLI 7: search of LoRA and models ---------- */
async function drawSearch(el) {
  const q = h('input', { type: 'search', placeholder: t('searchQ'), style: 'max-width:340px' });
  const src = h('select', {}, ...['tout', 'civitai', 'huggingface'].map((v) => h('option', { value: v }, v)));
  const task = h('select', {}, h('option', { value: '' }, 'LoRA'), ...['image', 'video', 'texte', 'code', 'voix'].map((v) => h('option', { value: v }, v)));
  const nsfw = h('input', { type: 'checkbox' });
  const out = h('div', {});
  const go = async () => {
    out.replaceChildren(h('p', { class: 'mute' }, '...'));
    try {
      const d = await api('search?' + new URLSearchParams({ q: q.value, source: src.value, tache: task.value, nsfw: nsfw.checked ? '1' : '0' }).toString(), undefined, 30000);
      const rows = (d.resultats || []).map((x) => h('tr', {},
        h('td', {}, x.source), h('td', {}, h('a', { href: x.url, target: '_blank', rel: 'noopener' }, String(x.nom))),
        h('td', {}, String(x.base || '-')), h('td', {}, String(x.telechargements || '-')),
        h('td', { class: 'mute' }, Object.entries(x.preregles || {}).map(([k, v]) => k + ' ' + v).join(', ') + ((x.mots_declencheurs || []).length ? ' · ' + x.mots_declencheurs.join(', ') : ''))));
      const errs = Object.entries(d.erreurs || {}).map(([k, v]) => h('p', { class: 'bad' }, k + ': ' + v));
      out.replaceChildren(...errs, rows.length ? h('table', {}, h('tbody', {}, ...rows)) : h('p', { class: 'mute' }, t('searchNone')));
    } catch (e) { out.replaceChildren(h('p', { class: 'bad' }, e.message)); }
  };
  q.addEventListener('keydown', (e) => { if (e.key === 'Enter') go(); });
  el.replaceChildren(h('article', { class: 'card' }, h('h2', {}, t('search')), h('p', { class: 'mute' }, t('searchHelp')),
    h('div', { class: 'row' }, q, src, task, h('label', {}, nsfw, ' ' + t('searchNsfw')), h('button', { class: 'primary', onclick: go }, t('searchGo'))), out));
}

/* ---------- first-launch wizard ---------- */
function drawWizard() {
  const m = S.settings.machine || {}, step = S.wizard;
  const body = [];
  if (step === 1) {
    body.push(h('p', {}, t('wNone')), h('h2', {}, t('wMachine')),
      h('p', {}, `${t('wRam')}: ${m.ram_gib ?? '?'} GiB | ${t('wBudget')}: ${m.budget_gib ?? '?'} GiB`),
      h('p', {}, `${t('wFit')}: ${m.params_b_4bit_max ?? '?'} ${t('billion')}. `, h('span', { class: 'mute' }, t('wFitNote'))));
  } else {
    body.push(h('p', {}, h('b', {}, t('wGen'))), h('p', { class: 'mute' }, t('wGenNote')),
      h('div', { class: 'row' }, h('button', { class: 'primary' + (S.wdata.generation ? '' : ' sec'), onclick: () => { S.wdata.generation = true; render(); } }, t('yes')),
        h('button', { class: 'primary' + (S.wdata.generation ? ' sec' : ''), onclick: () => { S.wdata.generation = false; render(); } }, t('no'))),
      h('p', { class: 'mute' }, `${t('where')}: ${S.settings.file}`));
    if (!S.session.token_set) {
      body.push(h('p', {}, h('b', {}, t('wToken'))), h('p', { class: 'mute' }, t('wTokenNote')),
        h('input', { type: 'password', id: 'wtoken', autocomplete: 'new-password', value: S.wdata.token || '', oninput: (e) => { S.wdata.token = e.target.value; const b = document.getElementById('wfinish'); if (b) b.disabled = !(S.session.can_write && e.target.value.length >= 12); } }));
    }
    if (!(S.session && S.session.can_write)) body.push(h('p', { class: 'bad' }, t('readonly')));
  }
  const nav = step === 1 ? [h('button', { class: 'primary', onclick: () => { S.wizard = 2; render(); } }, t('next'))]
    : [h('button', { class: 'secondary outline', onclick: () => { S.wizard = 1; render(); } }, t('back')),
       h('button', { class: 'primary', id: 'wfinish', disabled: !(S.session && S.session.can_write && (S.session.token_set || (S.wdata.token || '').length >= 12)), onclick: async () => {
         const body = { generation: S.wdata.generation, lang }; if (!S.session.token_set) body.new_token = S.wdata.token;
         const r = await guarded(() => api('wizard', body));
         if (r) {
           toast(t('wSaved')); S.wizard = 0;
           if (r.relogin) { await guarded(() => api('login', { token: S.wdata.token })); }
           S.wdata.token = ''; S.session = await api('session'); await loadSettings(); render();
         }
       } }, t('finish'))];
  return h('div', { class: 'overlay' }, h('article', { class: 'card' }, h('div', { class: 'steps' }, `${step}/2`), h('h1', {}, t('wTitle')), ...body,
    h('div', { class: 'row' }, ...nav, h('button', { class: 'secondary outline', onclick: () => { sessionStorage.setItem('pli-skip-wizard', '1'); S.wizard = 0; render(); } }, t('later')))));
}

/* ---------- confirmation box ---------- */
function confirmBox(title, kids, okLabel) {
  return new Promise((resolve) => {
    const close = (v) => { box.remove(); resolve(v); };
    const box = h('div', { class: 'overlay' }, h('article', { class: 'card' }, h('h1', {}, title), ...kids,
      h('div', { class: 'row' }, h('button', { class: 'primary', onclick: () => close(true) }, okLabel || t('confirm')), h('button', { class: 'secondary outline', onclick: () => close(false) }, t('cancel')))));
    document.body.append(box);
  });
}
function show(v) { return v === null || v === undefined ? t('unset') : Array.isArray(v) ? v.join(',') : String(v); }

/* ---------- model and guided reload ---------- */
function verdictBadge(c) {
  const cls = c.state === 'fits' ? 'live' : c.state === 'tight' ? 'restart' : c.state === 'no' ? 'key' : '';
  return h('span', { class: 'badge ' + cls }, c.state === 'unknown' ? t('unknownSize') : t(c.state));
}
async function drawRecommend(can) {
  const use = S.recUse || 'server';
  const r = await api('recommend?use=' + use);
  const mc = r.machine;
  const pick = (u) => h('button', { class: 'secondary' + (u === use ? '' : ' outline'), onclick: () => { S.recUse = u; render(); } }, t(u === 'server' ? 'useServer' : 'useWorkstation'));
  const gb = (b) => (b / 2 ** 30).toFixed(1);
  const row = (c) => {
    const d = c.download;
    const state = !d ? h('button', { class: 'secondary outline', disabled: !can, onclick: async () => { const x = await guarded(() => api('download', { model: c.model })); if (x) { toast(t('downloadStarted')); render(); } } }, t('download'))
      : d.state === 'running' ? h('span', {}, `${gb(d.done_bytes)} / ${gb(d.total_bytes)} GB, ${d.workers} ${t('filesAtOnce')}`)
      : d.state === 'done' ? h('span', { class: 'badge live' }, t('downloaded')) : h('span', { class: 'bad' }, d.error || t('failed'));
    return h('tr', {}, h('td', {}, t('cat_' + c.category)), h('td', {}, c.title, c.variant !== 'full' ? h('span', { class: 'badge' }, t('lowMemory')) : null),
      h('td', {}, `${c.memory_gb} GB` + (c.estimated ? ' *' : '')), h('td', { class: 'mute' }, c.why), h('td', {}, state));
  };
  if (r.choices.some((c) => c.download && c.download.state === 'running')) setTimeout(() => { if (S.tab === 'model') render(); }, 2000);
  return h('article', { class: 'card' }, h('h2', {}, t('recTitle')),
    h('p', {}, `${mc.chip}, ${mc.ram_gb} GB` + (mc.disk_read_mb_s ? `, ${t('diskReads')} ${Math.round(mc.disk_read_mb_s)} MB/s` : '')),
    h('div', { class: 'row' }, pick('server'), pick('workstation'), h('span', { class: 'mute' }, `${t('budget')}: ${r.budget_gb} GB`)),
    h('table', {}, h('tr', {}, h('th', {}, t('category')), h('th', {}, t('model')), h('th', {}, t('memory')), h('th', {}, ''), h('th', {})), ...r.choices.map(row)),
    ...r.notes.map((n) => h('p', { class: 'mute' }, n)), h('p', { class: 'mute' }, t('recNote')));
}
async function drawProfiles(can) {     // PLI-auto: the context profiles, seen and edited here
  const r = await api('context_profiles');
  if (!S.prof) S.prof = JSON.parse(JSON.stringify(r.profiles));
  const d = S.prof, st = (r.stats && r.stats.profiles) || {}, groups = Object.keys(d.groups);
  const save = async (data) => { const x = await guarded(() => api('context_profiles', { profiles: data })); if (x) { S.prof = null; toast(t('saved')); render(); } };
  const row = (name) => {
    const p = d.profiles[name], s = st[name] || {};
    const drops = h('div', { class: 'row' }, ...groups.map((g) => h('label', { class: 'mute' }, h('input', { type: 'checkbox', disabled: !can || name === 'complet', checked: (p.drop || []).includes(g),
      onchange: (e) => { const set = new Set(p.drop || []); e.target.checked ? set.add(g) : set.delete(g); p.drop = [...set]; } }), ' ' + g)));
    const outside = Object.entries(s.outside_tools || {}).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([n, c]) => `${n} (${c})`).join(', ');
    return h('tr', {}, h('td', { class: 'mono' }, name),
      h('td', {}, h('input', { type: 'text', value: p.description || '', disabled: !can, onchange: (e) => { p.description = e.target.value; } })),
      h('td', {}, drops),
      h('td', {}, h('input', { type: 'text', value: (p.skills || []).join(', '), disabled: !can, onchange: (e) => { p.skills = e.target.value.split(',').map((x) => x.trim()).filter(Boolean); } })),
      h('td', {}, String(s.plans || 0)), h('td', {}, s.inside_pct == null ? '-' : s.inside_pct + ' %'), h('td', { class: 'mute' }, outside || '-'),
      h('td', {}, name === 'complet' ? null : h('button', { class: 'secondary outline', disabled: !can, onclick: () => { delete d.profiles[name]; render(); } }, t('profDel'))));
  };
  const name = h('input', { type: 'text', placeholder: t('profName'), maxlength: 32 });
  const add = () => { const n = name.value.trim().toLowerCase(); if (n && !d.profiles[n]) { d.profiles[n] = { description: n, drop: [], skills: [] }; render(); } };
  const thr = h('input', { type: 'number', min: 0, max: 1, step: 0.05, value: d.threshold, disabled: !can, onchange: (e) => { d.threshold = parseFloat(e.target.value); } });
  return h('article', { class: 'card' }, h('h2', {}, t('profTitle')), h('p', { class: 'mute' }, t('profNote')),
    h('div', { class: 'row' }, h('span', {}, t('profThreshold')), thr),
    h('table', {}, h('tr', {}, h('th', {}, 'Profile'), h('th', {}, 'Description'), h('th', {}, t('profDrops')), h('th', {}, t('profSkills')),
      h('th', {}, t('profPlans')), h('th', {}, t('profInside')), h('th', {}, t('profOutside')), h('th', {})), ...Object.keys(d.profiles).map(row)),
    h('div', { class: 'row' }, name, h('button', { class: 'secondary outline', disabled: !can, onclick: add }, t('profAdd')),
      h('button', { class: 'secondary', disabled: !can, onclick: () => save(d) }, t('save')),
      h('button', { class: 'secondary outline', disabled: !can, onclick: () => save(r.default) }, t('profDefaults'))),
    h('p', { class: 'mute mono' }, r.file));
}
async function drawConfigs(can) {      // PLI 7.8.0: saved configurations (pli config:save / config:use)
  const r = await api('configs');
  const name = h('input', { type: 'text', placeholder: t('configName'), maxlength: 64 });
  const save = async () => { const x = await guarded(() => api('config_save', { name: name.value.trim() })); if (x) { toast(t('saved')); render(); } };
  const use = async (n) => { const x = await guarded(() => api('config_use', { name: n })); if (x) { toast(t('configUsed')); render(); } };
  const when = (m) => new Date(m * 1000).toLocaleString();
  return h('article', { class: 'card' }, h('h2', {}, t('configsTitle')), h('p', { class: 'mute' }, t('configsNote')),
    h('div', { class: 'row' }, name, h('button', { class: 'secondary', disabled: !can, onclick: save }, t('configSave'))),
    r.configs.length ? h('table', {}, ...r.configs.map((c) => h('tr', {}, h('td', {}, c.name), h('td', { class: 'mute' }, when(c.mtime)),
      h('td', {}, h('button', { class: 'secondary outline', disabled: !can, onclick: () => use(c.name) }, t('configUse')))))) : h('p', { class: 'mute' }, t('configsNone')));
}
async function drawModel(el) {
  if (!S.schema) S.schema = await api('schema');
  const [m, plan] = await Promise.all([api('models'), api('reload')]);
  let rec = null;
  try { rec = await drawRecommend(S.session && S.session.can_write); } catch (e) { rec = null; }
  let cfgs = null;
  try { cfgs = await drawConfigs(S.session && S.session.can_write); } catch (e) { cfgs = null; }
  let profs = null;
  try { profs = await drawProfiles(S.session && S.session.can_write); } catch (e) { profs = null; }
  const can = S.session && S.session.can_write, mc = m.machine;
  const apply = h('input', { type: 'checkbox', checked: !!S.useProfile, onchange: (e) => { S.useProfile = e.target.checked; } });
  const pick = async (id) => { const r = await guarded(() => api('model', { model: id, apply_profile: !!S.useProfile })); if (r) { toast(t('saved')); render(); } };
  const lignes = m.candidates.map((c) => h('tr', {}, h('td', {}, c.id, c.id === m.chosen ? h('span', { class: 'badge live' }, t('chosen')) : null, c.id === m.current ? h('span', { class: 'badge' }, t('currentModel')) : null),
    h('td', { class: 'mono' }, c.model_type), h('td', {}, c.weights_gib != null ? c.weights_gib + ' GiB' : '-'), h('td', {}, verdictBadge(c), c.headroom_gib != null ? h('span', { class: 'mute' }, ` ${t('room')} ${c.headroom_gib} GiB`) : null),
    h('td', {}, h('button', { class: 'secondary outline', disabled: !can, onclick: () => pick(c.id) }, t('choose')))));
  const other = h('input', { type: 'text', placeholder: t('otherModel'), style: 'max-width:420px' });
  const cardMachine = h('article', { class: 'card' }, h('h2', {}, t('machine')),
    h('div', {}, `${t('ram')}: ${mc.ram_gib} GiB | ${t('chip')}: ${mc.chip || '?'} | ${t('budget')}: ${mc.budget_gib} GiB${mc.budget_explicit ? ' (' + t('budgetExplicit') + ')' : ''} | ${t('processReserve')}: ${mc.process_gib} GiB | ${t('weightsMax')}: ${mc.weights_gib_max} GiB`),
    mc.profile_suggested ? h('div', { class: 'row' }, h('label', {}, apply, ' ' + t('useProfile') + ' ' + mc.profile_suggested)) : null,
    h('p', { class: 'mute' }, t('estimateNote')));
  const cardModels = h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, t('onDisk')),
    m.candidates.length ? h('table', {}, h('tr', {}, h('th', {}, t('model')), h('th', {}, 'type'), h('th', {}, t('weights')), h('th', {}, ''), h('th', {})), ...lignes) : h('p', { class: 'mute' }, t('none')),
    h('div', { class: 'row' }, other, h('button', { class: 'secondary outline', disabled: !can, onclick: () => other.value.trim() && pick(other.value.trim()) }, t('check'))),
    (m.known || []).filter((k) => !k.on_disk).length ? h('details', {}, h('summary', { class: 'mute' }, t('notOnDisk')),
      ...m.known.filter((k) => !k.on_disk).map((k) => h('div', { class: 'mono' }, `${k.family}: ${k.id} | ${t('pullHint')} pli pull ${k.id}`))) : null);
  const cur = m.no_model ? null : h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, t('currentModel')), h('div', { class: 'big' }, m.current || '-'));
  const groupNames = { draft: t('groupDraft'), context: t('groupContext'), ane: t('groupAne') };
  const byKey = Object.fromEntries(S.schema.settings.map((x) => [x.key, x]));
  const groups = m.no_model ? [] : Object.entries(plan.groups).map(([g, keys]) => h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, groupNames[g] || g),
    ...keys.filter((k) => byKey[k]).map((k) => h('div', { class: 'setting' }, h('div', {}, h('b', {}, k), info(byKey[k].help), byKey[k].hot ? null : h('span', { class: 'badge restart' }, t('badgeRestart'))), h('div', {}, inputFor(byKey[k]))))));
  const target = plan.model;
  const ok = h('input', { type: 'checkbox' }), force = h('input', { type: 'checkbox' }), over = h('input', { type: 'checkbox' });
  const go = h('button', { class: 'primary', disabled: true, onclick: async () => {
    const body = { confirm: true }; if (target) body.model = target; if (force.checked) body.force = true; if (over.checked) body.override = true;
    const r = await guarded(() => api('reload', body));
    if (r) restartWatch();
  } }, plan.no_model ? t('loadNow') : t('reloadNow'));
  const refresh = () => { go.disabled = !(can && ok.checked && plan.can_reload && (plan.in_flight === 0 || force.checked)); };
  [ok, force].forEach((x) => x.addEventListener('change', refresh)); refresh();
  const pend = plan.pending.length ? h('table', {}, h('tr', {}, h('th', {}, t('setting')), h('th', {}, t('from')), h('th', {}, t('to')), h('th', {})),
    ...plan.pending.map((x) => h('tr', {}, h('td', { class: 'mono' }, x.key), h('td', { class: 'mono' }, show(x.from)), h('td', { class: 'mono' }, show(x.to)),
      h('td', {}, x.launch_wins ? h('span', { class: 'bad' }, t('launchWinsNote')) : null)))) : h('p', { class: 'mute' }, t('nothingPending'));
  const cardReload = h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, plan.no_model ? t('loadTitle') : t('reloadTitle')),
    h('div', {}, h('b', {}, t('chosenModel') + ': '), target || '-'), plan.no_model ? null : pend,
    plan.in_flight ? h('p', { class: 'bad' }, `${plan.in_flight} ${t('inFlight')}`, ' ', h('label', {}, force, ' ' + t('force'))) : null,
    !plan.no_model && plan.supervised ? h('p', { class: 'mute' }, t('supervisedNote')) : null,
    h('p', { class: 'mute' }, t('backupBefore') + ': ' + plan.backup_folder), plan.command ? h('p', { class: 'mono' }, t('command') + ': ' + plan.command.join(' ')) : h('p', { class: 'bad' }, t('cannotReload')),
    h('div', { class: 'row' }, h('label', {}, ok, ' ' + t('understand'))), h('div', { class: 'row' }, go));
  el.replaceChildren(...[m.no_model ? h('article', { class: 'card' }, h('p', { class: 'bad' }, t('noModelBanner'))) : null, rec, cfgs, profs, cardMachine, cur, cardModels, ...groups, cardReload].filter(Boolean));
  drawPendingBar();
}
function restartWatch() {
  const box = h('div', { class: 'overlay' }, h('article', { class: 'card' }, h('h1', {}, t('restarting')), h('p', {}, t('restartingText'))));
  document.body.append(box);
  let seenDown = false;
  const tick = setInterval(async () => {
    try { const r = await fetch('/ui/api/session', { credentials: 'same-origin' }); if (r.ok && seenDown) { clearInterval(tick); location.reload(); } }
    catch (e) { seenDown = true; }
  }, 2000);
  setTimeout(() => { seenDown = true; }, 6000);             // a restart so quick that no request failed
}

/* ---------- profiles ---------- */
async function drawProfiles(el) {
  const d = await api('profiles'), can = S.session && S.session.can_write;
  const name = h('input', { type: 'text', placeholder: t('profileName'), maxlength: 40 });
  const diffList = (p) => p.changes.length ? h('table', {}, h('tr', {}, h('th', {}, t('setting')), h('th', {}, t('from')), h('th', {}, t('to'))),
    ...p.changes.map((x) => h('tr', {}, h('td', { class: 'mono' }, x.key, x.hot ? h('span', { class: 'badge live' }, t('badgeLive')) : h('span', { class: 'badge restart' }, t('badgeRestart'))), h('td', { class: 'mono' }, show(x.from)), h('td', { class: 'mono' }, show(x.to))))) : h('p', { class: 'mute' }, t('noChange'));
  const cards = Object.entries(d.profiles).map(([n, p]) => h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, n, p.active ? h('span', { class: 'badge live' }, t('active')) : null),
    h('div', { class: 'mute' }, `${p.keys} ${t('setting')}`), p.active ? null : h('details', {}, h('summary', {}, `${t('changesIf')} ${p.changes.length}`), diffList(p)),
    h('div', { class: 'row' },
      h('button', { class: 'primary', disabled: !can || p.active, onclick: async () => {
        if (!(await confirmBox(`${t('activate')}: ${n}`, [diffList(p), p.needs_restart.length ? h('p', { class: 'mute' }, `${t('needsReload')}: ${p.needs_restart.join(', ')}`) : null].filter(Boolean), t('activate')))) return;
        const r = await guarded(() => api('profile', { action: 'activate', name: n })); if (r) { report(r); await loadSettings(); render(); }
      } }, t('activate')),
      h('button', { class: 'secondary outline', disabled: !can, onclick: async () => {
        if (!(await confirmBox(`${t('delete')}: ${n}`, [], t('delete')))) return;
        const r = await guarded(() => api('profile', { action: 'delete', name: n })); if (r) { toast(t('deleted')); await loadSettings(); render(); }
      } }, t('delete')))));
  el.replaceChildren(h('article', { class: 'card' }, h('p', { class: 'mute' }, t('profilesHelp')),
    h('div', { class: 'row' }, h('b', {}, t('saveCurrent') + ':'), name, h('button', { class: 'primary', disabled: !can, onclick: async () => {
      const r = await guarded(() => api('profile', { action: 'save', name: name.value.trim() })); if (r) { toast(t('saved')); render(); }
    } }, t('save')))), ...(cards.length ? cards : [h('p', { class: 'mute' }, t('none'))]),
    d.machine_profiles.length ? h('article', { class: 'card', style: 'margin-top:14px' }, h('h2', {}, t('machineProfiles')), h('div', { class: 'mono' }, d.machine_profiles.join(', '))) : null);
}

/* ---------- render ---------- */
async function render() {
  S.redraw = [];
  drawHeader();
  document.querySelectorAll('.overlay').forEach((n) => n.remove());
  const view = document.getElementById('view');
  try {
    if (!(S.session && S.session.can_read)) { view.replaceChildren(h('article', { class: 'card' }, h('p', {}, t('loginNeeded')))); return; }
    if (!S.settings) await loadSettings();
    if (S.settings.first_run && !S.wizard && !sessionStorage.getItem('pli-skip-wizard')) S.wizard = 1;
    if (S.tab === 'monitor') drawMonitor(view);
    else if (S.tab === 'model') await drawModel(view);
    else if (S.tab === 'profiles') await drawProfiles(view);
    else if (S.tab === 'live') { if (!S.schema) S.schema = await api('schema'); drawLive(view); }
    else if (S.tab === 'settings') await drawSettings(view);
    else if (S.tab === 'caches') await drawCaches(view);
    else if (S.tab === 'try') await drawTry(view);
    else if (S.tab === 'connection') await drawConnection(view);
    else if (S.tab === 'backups') await drawBackups(view);
    else if (S.tab === 'guards') await drawGuards(view);
    else if (S.tab === 'search') await drawSearch(view);
    if (S.wizard) document.body.append(drawWizard());
  } catch (e) { view.replaceChildren(h('p', { class: 'bad' }, e.message)); }
}

(async function start() {
  S.session = await api('session').catch(() => ({ can_write: false }));
  if (shownTabs().includes(location.hash.slice(1))) S.tab = location.hash.slice(1);
  if (S.session.no_model && !TABS.includes(location.hash.slice(1))) S.tab = 'model';
  await render();
  poll();
  setInterval(poll, 2000);
})();
