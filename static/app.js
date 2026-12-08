const $ = (id) => document.getElementById(id);
let token = localStorage.getItem('stt_token') || '';
let registerMode = false;

// ---------- helpers ----------
function h(tag, props = {}, ...kids) {           // safe DOM builder: never uses innerHTML
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'onclick') e.onclick = v; else if (k === 'class') e.className = v; else e[k] = v;
  }
  kids.forEach((c) => e.append(c));
  return e;
}
async function api(path, opts = {}) {
  const headers = { Authorization: `Bearer ${token}`, ...(opts.headers || {}) };
  if (opts.json) { headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(opts.json); }
  const r = await fetch(path, { ...opts, headers });
  if (r.status === 401) { logout(); throw new Error('Session expired'); }
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(msg);
  }
  return r.status === 204 ? null : r;
}
const json = async (path, opts) => (await api(path, opts)).json();
function toast(msg, action) {
  const t = $('toast'); t.textContent = msg; t.style.display = 'block';
  if (action) t.append(h('button', { onclick: () => { action.fn(); t.style.display = 'none'; } }, action.label));
  clearTimeout(toast.timer); toast.timer = setTimeout(() => (t.style.display = 'none'), 6000);
}
const fmtDur = (ms) => ms == null ? '–' : `${Math.floor(ms / 60000)}:${String(Math.floor(ms / 1000) % 60).padStart(2, '0')}`;
const fmtDate = (s) => new Date(s).toLocaleString();

// ---------- views ----------
function show(view) {
  for (const v of ['login', 'recorder', 'dashboard', 'detail']) $('view-' + v).hidden = v !== view;
  $('nav').hidden = view === 'login';
  document.querySelectorAll('nav [data-view]').forEach((b) =>
    b.classList.toggle('active', b.dataset.view === (view === 'detail' ? 'dashboard' : view)));
  if (view === 'dashboard') loadList();
}
document.querySelectorAll('nav [data-view]').forEach((b) => (b.onclick = () => show(b.dataset.view)));

function logout() { token = ''; localStorage.removeItem('stt_token'); stopRecording(); show('login'); }
$('logout').onclick = logout;

// ---------- auth ----------
$('toggle-auth').onclick = (e) => {
  e.preventDefault(); registerMode = !registerMode;
  $('login-title').textContent = registerMode ? 'Register' : 'Log in';
  $('toggle-auth').textContent = registerMode ? 'Have an account? Log in' : 'Need an account? Register';
};
$('login-form').onsubmit = async (e) => {
  e.preventDefault(); $('login-error').textContent = '';
  try {
    const r = await fetch(`/api/auth/${registerMode ? 'register' : 'login'}`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email: $('email').value, password: $('password').value }),
    });
    const j = await r.json();
    if (!r.ok) throw new Error(typeof j.detail === 'string' ? j.detail : 'Check email and password (8+ chars)');
    token = j.access_token; localStorage.setItem('stt_token', token); show('recorder');
  } catch (err) { $('login-error').textContent = err.message; }
};

// ---------- live recorder ----------
let lastSpeaker = null;
let ws, ctx, stream, node, recording = false, transcriptId = null, retries = 0, saveTimer = null, serverReady = false;
const setStatus = (s) => ($('status').textContent = s);

async function startRecording() {
  $('rec-error').textContent = '';
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
  } catch { $('rec-error').textContent = 'Microphone access was denied. Allow it in the browser and try again.'; return; }
  ctx = new AudioContext();
  await ctx.audioWorklet.addModule('/static/audio-worklet.js');
  node = new AudioWorkletNode(ctx, 'pcm-processor');
  ctx.createMediaStreamSource(stream).connect(node);
  node.port.onmessage = ({ data }) => {
    $('meter-bar').style.width = Math.min(100, data.level * 400) + '%';
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(data.pcm);
  };
  recording = true; retries = 0; transcriptId = null; serverReady = false; lastSpeaker = null;
  $('rec').textContent = 'Stop'; $('rec').setAttribute('aria-pressed', 'true');
  openSocket();
}

function openSocket() {
  setStatus(retries ? 'Reconnecting…' : 'Connecting');
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/transcribe?token=${encodeURIComponent(token)}`);
  ws.onopen = () => ws.send(JSON.stringify({
    type: 'start', sample_rate: 16000, script: $('script').value,
    denoise: $('denoise').checked, diarize: $('diarize').checked,
    ...(transcriptId ? { transcript_id: transcriptId } : {}),
  }));
  ws.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.type === 'loading') {
      setStatus('Loading model…');
      $('rec-error').textContent = 'Loading the speech model. The first run downloads it and can take several minutes; recording starts when it is ready. Press Stop to cancel.';
    }
    else if (m.type === 'started') { serverReady = true; transcriptId = m.transcript_id; retries = 0; setStatus('Listening'); $('rec-error').textContent = ''; }
    else if (m.type === 'partial') $('partial').textContent = m.text;
    else if (m.type === 'final') {
      if (m.speaker && m.speaker !== lastSpeaker) {      // new speaker: start a new labelled line
        lastSpeaker = m.speaker;
        $('finals').textContent += ($('finals').textContent ? '\n' : '') + m.speaker + ': ';
      }
      $('finals').textContent += m.text + ' '; $('partial').textContent = '';
    }
    else if (m.type === 'saved') {
      clearTimeout(saveTimer); setStatus('Saved');
      if (m.incomplete) $('rec-error').textContent = 'Saved, but the last few seconds were not transcribed in time. The speech model is slow on this machine; try a smaller WHISPER_MODEL.';
      else toast('Transcript saved');
    }
    else if (m.type === 'error') {
      $('rec-error').textContent = m.code === 'engine_unavailable'
        ? `Speech engine unavailable: ${m.detail || ''}` : `Error: ${m.code}`;
      if (m.code === 'engine_unavailable' || m.code === 'unauthorized') stopRecording(true);
    }
  };
  ws.onclose = () => {
    if (!recording) {                    // closed after Stop
      if ($('status').textContent === 'Saving') {
        clearTimeout(saveTimer); setStatus('Idle');
        $('rec-error').textContent = 'Connection closed before saving was confirmed. Check History: finished sentences are saved as they arrive.';
      }
      return;
    }
    if (retries < 5) { retries++; setTimeout(() => recording && openSocket(), 800 * retries); }
    else { $('rec-error').textContent = 'Connection lost. Your text so far is saved.'; stopRecording(true); }
  };
}

function stopRecording(abort = false) {
  if (!recording && !ctx) return;
  recording = false;
  $('rec').textContent = 'Start'; $('rec').setAttribute('aria-pressed', 'false'); $('meter-bar').style.width = '0';
  stream && stream.getTracks().forEach((t) => t.stop());
  node && node.disconnect(); ctx && ctx.close(); stream = node = ctx = null;
  // Stop pressed before the server was ready (model still loading): just cancel, don't wait to save.
  if (ws && ws.readyState === WebSocket.OPEN && !abort && serverReady) {
    setStatus('Saving'); ws.send(JSON.stringify({ type: 'stop' }));
    // The server gives up waiting after ~20 s; if even that reply never comes, stop hanging.
    saveTimer = setTimeout(() => {
      if ($('status').textContent === 'Saving') {
        setStatus('Idle'); ws.close();
        $('rec-error').textContent = 'Saving is taking too long. Finished sentences are saved as they arrive, so check History.';
      }
    }, 30000);
  }
  else if (ws) { ws.close(); setStatus('Idle'); }
}
$('rec').onclick = () => (recording ? stopRecording() : startRecording());
$('copy').onclick = () => navigator.clipboard.writeText($('finals').textContent.trim()).then(() => toast('Copied'));
$('clear').onclick = () => { lastSpeaker = null; $('finals').textContent = ''; $('partial').textContent = ''; };

// ---------- dashboard ----------
let page = 1, totalPages = 1, selected = new Set();
async function loadList() {
  const qs = new URLSearchParams({ q: $('q').value, page, size: 10, sort: $('sort').value, trash: $('trash').checked });
  try {
    const d = await json('/api/transcripts?' + qs);
    totalPages = Math.max(1, Math.ceil(d.total / d.size));
    $('pageinfo').textContent = `Page ${d.page} of ${totalPages} (${d.total})`;
    $('prev').disabled = page <= 1; $('next').disabled = page >= totalPages;
    selected.clear(); updateBulk();
    const body = $('table').tBodies[0]; body.replaceChildren();
    if (!d.items.length) body.append(h('tr', {}, h('td', { colSpan: 7, class: 'muted' }, 'Nothing here yet.')));
    for (const t of d.items) {
      const cb = h('input', { type: 'checkbox', onchange: () => { cb.checked ? selected.add(t.id) : selected.delete(t.id); updateBulk(); } });
      const actions = $('trash').checked
        ? h('a', { onclick: () => restore(t.id) }, 'Restore')
        : h('a', { onclick: () => openDetail(t.id) }, 'Open');
      body.append(h('tr', {},
        h('td', {}, cb),
        h('td', {}, t.title + (t.is_edited ? ' ✎' : '')),
        h('td', {}, fmtDate(t.created_at)), h('td', {}, fmtDur(t.duration_ms)),
        h('td', {}, t.languages || '–'), h('td', { class: 'snip' }, t.snippet), h('td', {}, actions)));
    }
  } catch (e) { toast(e.message); }
}
function updateBulk() { $('bulk-del').hidden = !selected.size || $('trash').checked; }
$('q').oninput = () => { page = 1; clearTimeout(loadList.t); loadList.t = setTimeout(loadList, 250); };
$('sort').onchange = $('trash').onchange = () => { page = 1; loadList(); };
$('prev').onclick = () => { page--; loadList(); };
$('next').onclick = () => { page++; loadList(); };
$('sel-all').onchange = (e) => document.querySelectorAll('#table tbody input[type=checkbox]').forEach((c) => { c.checked = e.target.checked; c.onchange(); });

async function restore(id) { await api(`/api/transcripts/${id}/restore`, { method: 'POST' }); toast('Restored'); loadList(); }
async function softDelete(ids) {
  if (!confirm(`Delete ${ids.length} transcript(s)? You can restore them from Trash for 30 days.`)) return false;
  for (const id of ids) await api(`/api/transcripts/${id}`, { method: 'DELETE' });
  toast(`Deleted ${ids.length}`, { label: 'Undo', fn: async () => { for (const id of ids) await api(`/api/transcripts/${id}/restore`, { method: 'POST' }); loadList(); } });
  return true;
}
$('bulk-del').onclick = async () => { if (await softDelete([...selected])) loadList(); };

// new transcript dialog (manual text or audio upload)
$('new-btn').onclick = () => $('new-dialog').showModal();
$('new-form').onsubmit = async (e) => {
  const ok = e.submitter && e.submitter.value === 'ok';
  if (!ok) return;
  try {
    const file = $('n-file').files[0];
    if (file) {
      const fd = new FormData(); fd.append('file', file);
      await api('/api/transcripts/upload?title=' + encodeURIComponent($('n-title').value), { method: 'POST', body: fd });
    } else {
      await api('/api/transcripts', { method: 'POST', json: { title: $('n-title').value, text: $('n-text').value } });
    }
    $('new-form').reset(); toast('Created'); loadList();
  } catch (err) { toast(err.message); }
};

// ---------- detail ----------
let current = null;
async function openDetail(id) {
  try { current = await json(`/api/transcripts/${id}`); } catch (e) { return toast(e.message); }
  show('detail'); renderDetail();
}
function renderDetail() {
  const t = current;
  $('d-title').value = t.title; $('d-text').value = t.full_text; $('d-error').textContent = '';
  $('d-meta').textContent = `${fmtDate(t.created_at)} · ${fmtDur(t.duration_ms)} · ${t.source}${t.engine ? ' · ' + t.engine : ''}${t.is_edited ? ' · edited' : ''}`;
  const box = $('segments'); box.replaceChildren();
  for (const s of t.segments) {
    const inp = h('input', { value: s.text_current, 'aria-label': `Segment ${s.seq}` });
    inp.onchange = async () => {
      try { current = await json(`/api/transcripts/${t.id}`, { method: 'PATCH', json: { segments: { [s.id]: inp.value } } }); renderDetail(); toast('Segment saved'); }
      catch (e) { $('d-error').textContent = e.message; }
    };
    const wrap = h('div', { style: 'flex:1' }, inp);
    if ($('d-orig').checked && s.text_original !== s.text_current) wrap.append(h('div', { class: 'orig' }, 'Original: ' + s.text_original));
    box.append(h('div', { class: 'seg' }, h('time', {}, (s.speaker ? s.speaker + ' · ' : '') + `${fmtDur(s.start_ms)}–${fmtDur(s.end_ms)}`), wrap));
  }
  for (const f of ['txt', 'srt', 'json']) $('x-' + f).onclick = (e) => { e.preventDefault(); download(t.id, f); };
}
$('d-orig').onchange = () => renderDetail();
$('back').onclick = () => show('dashboard');
$('d-save').onclick = async () => {
  try { current = await json(`/api/transcripts/${current.id}`, { method: 'PATCH', json: { title: $('d-title').value } }); renderDetail(); toast('Saved'); }
  catch (e) { $('d-error').textContent = e.message; }
};
$('d-save-text').onclick = async () => {
  try { current = await json(`/api/transcripts/${current.id}`, { method: 'PATCH', json: { text: $('d-text').value } }); renderDetail(); toast('Text saved'); }
  catch (e) { $('d-error').textContent = e.message; }
};
$('d-del').onclick = async () => { if (await softDelete([current.id])) show('dashboard'); };
$('d-speak').onclick = async () => {
  try { const r = await api(`/api/transcripts/${current.id}/speak`, { method: 'POST' }); new Audio(URL.createObjectURL(await r.blob())).play(); }
  catch (e) { $('d-error').textContent = e.message; }
};
async function download(id, fmt) {
  const r = await api(`/api/transcripts/${id}/export?format=${fmt}`);
  const a = h('a', { href: URL.createObjectURL(await r.blob()), download: `transcript-${id}.${fmt}` });
  a.click(); URL.revokeObjectURL(a.href);
}

show(token ? 'recorder' : 'login');
