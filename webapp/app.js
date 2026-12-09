const app = {
  sport: 'NBA',
  games: [],
  slip: [],
  props: [],
  game: null,
  lockData: null,
  lockFilter: 'all',
  lockSearch: '',
  lockSort: 'score',
};
let performanceTimer = null, performanceLoading = false;
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const sports = ['NBA', 'NFL', 'NHL', 'CBB', 'CFB'];

function toast(t) {
  const e = $('#toast');
  e.textContent = t;
  e.classList.add('show');
  setTimeout(() => e.classList.remove('show'), 2600);
}

async function api(url, opts = {}) {
  const r = await fetch(url, { headers: { 'Content-Type': 'application/json' }, ...opts });
  const text = await r.text();
  let j = {};
  try { j = text ? JSON.parse(text) : {}; } catch (_) { j = { error: text || 'Invalid server response' }; }
  if (!r.ok) throw Error(j.error || `Request failed (${r.status})`);
  return j;
}

function amDec(am) { am = Number(am) || -110; return am > 0 ? 1 + am / 100 : 1 + 100 / Math.abs(am); }
function extractOdds(bookOdds, decimalFallback) {
  const s = String(bookOdds || '').trim();
  const m = s.match(/^([+-]?\d+)/);
  const am = m ? Number(m[1]) : -110;
  const decMatch = s.match(/\(([0-9.]+)\)/);
  const dec = decMatch ? Number(decMatch[1]) : (Number(decimalFallback) || amDec(am));
  return { am, dec };
}
function intelSummary(sources) {
  if (!sources) return 'Feed status unavailable';
  return Object.entries(sources).map(([name, value]) =>
    `${name === 'x' ? 'X' : name.replaceAll('_', ' ')}: ${String(value.status || 'unknown').replaceAll('_', ' ')} (${Number(value.count || 0)} items${value.reason ? `; ${value.reason}` : ''})`
  ).join(' · ');
}
function roleSummary(item, minutesKey = 'minutes_projected', availabilityKey = 'availability_status', probabilityKey = 'availability_probability') {
  const mins = item[minutesKey] ?? item['Projected Minutes'], prob = item[probabilityKey] ?? item['Availability Probability'], status = item[availabilityKey] || item['Availability'];
  const avg = item.minutes_l10_average ?? item['L10 Minutes'], low = item.minutes_recent_low, high = item.minutes_recent_high;
  const range = low != null ? `${Number(low).toFixed(1)}–${Number(high).toFixed(1)}` : (item['Recent Minutes Range'] && item['Recent Minutes Range'] !== 'Unavailable' ? item['Recent Minutes Range'] : null);
  const minutes = mins == null ? 'Minutes projection unavailable' : `Projected ${Number(mins).toFixed(1)} MIN${avg != null ? ` (L10 ${Number(avg).toFixed(1)})` : ''}${range ? `; recent range ${range}` : ''}`;
  const availability = String(status || '').includes('not confirmed active') ? 'No injury flag found (not confirmation of active status)' : prob == null ? 'Availability not reported' : `${status || 'Status unconfirmed'} · ${Math.round(Number(prob) > 1 ? Number(prob) : Number(prob) * 100)}% estimated to play`;
  return `${minutes} · ${availability}`;
}

async function checkBackendHealth() {
  try {
    const h = await api('/api/health');
    const pill = $('#backend-status-pill'), est = $('#engine-status');
    if (h.lock_brain) {
      if (pill) pill.innerHTML = '<i></i> BRAIN 2.1 LIVE';
      if (est) est.textContent = '2.1 Ready';
    } else {
      if (pill) pill.innerHTML = '<i></i> RESTART NEEDED';
      if (est) est.textContent = 'Stale Server';
    }
  } catch (e) {
    const pill = $('#backend-status-pill');
    if (pill) pill.textContent = 'OFFLINE';
  }
}

async function setupLadder() {
  const gameSel = $('#ladder-game');
  if (!app.games.length) { await loadGames(); }
  gameSel.innerHTML = (app.games || []).map((g, i) => `<option value="${i}">${esc(g.away_name)} @ ${esc(g.home_name)}</option>`).join('') || '<option value="">No games on this slate</option>';
  gameSel.onchange = loadLadderPlayers;
  await loadLadderPlayers();
}
async function loadLadderPlayers() {
  const g = app.games[+$('#ladder-game').value];
  const sel = $('#ladder-player');
  $('#ladder-summary').textContent = '';
  $('#ladder-body').innerHTML = '';
  if (!g) { sel.innerHTML = '<option value="">No game selected</option>'; return; }
  sel.innerHTML = '<option value="">Loading players…</option>';
  try {
    const d = await api('/api/ladder', { method: 'POST', body: JSON.stringify({ sport: app.sport, event_id: g.event_id }) });
    const players = d.players || [];
    sel.dataset.players = JSON.stringify(players);
    sel.innerHTML = players.length ? players.map((p, i) => `<option value="${i}">${esc(p.player)} — ${esc(p.market)}${p.has_logs === false ? ' · ODDS ONLY' : ''}${p.has_alts ? '' : ' · model'}</option>`).join('') : '<option value="">No players modelled</option>';
    sel.onchange = renderLadder;
    if (players.length) { await renderLadder(); }
  } catch (e) { sel.innerHTML = `<option value="">${esc(e.message)}</option>`; }
}
async function renderLadder() {
  const g = app.games[+$('#ladder-game').value];
  let players = []; try { players = JSON.parse($('#ladder-player').dataset.players || '[]'); } catch (e) { players = []; }
  const p = players[+$('#ladder-player').value];
  if (!g || !p) return;
  $('#ladder-body').innerHTML = '<div class="empty">Building ladder…</div>';
  try {
    const d = await api('/api/ladder', { method: 'POST', body: JSON.stringify({ sport: app.sport, event_id: g.event_id, player: p.player, market: p.market }) });
    const proj = d.projection != null ? Number(d.projection).toFixed(1) : '—';
    $('#ladder-summary').innerHTML = `<p><b>${esc(d.player)}</b> · ${esc(d.market)} · projection ${proj} · L5 ${esc(d.l5 ?? '—')} · L10 ${esc(d.l10 ?? '—')} · form <b>${esc(d.form_label || 'Unknown')}</b></p><p class="muted">${esc(d.note || '')}</p>`;
    const rungs = d.rungs || [];
    $('#ladder-body').innerHTML = rungs.length ? `<div class="props-grid">${rungs.map((r, i) => `<article class="result-card candidate-card"><div class="eyebrow">${r.form_blocked ? 'BLOCKED BY FORM' : 'LADDER RUNG'}</div><h3>Over ${r.line} ${esc(d.market)}</h3><div class="result-meta"><b>${r.odds > 0 ? '+' : ''}${r.odds}</b><span>${r.hit_prob}% model</span><span>${r.implied}% implied</span><span>${r.ev_edge > 0 ? '+' : ''}${r.ev_edge}% edge</span><span>${esc(r.source)}</span></div><div class="muted">L10 record ${esc(r.l10_record)}${r.form_reason ? ' · ' + r.form_reason : ''}</div><div class="candidate-actions"><button class="chart-mini-btn" data-rung-chart="${i}" type="button">📊 Chart</button><button class="add-btn" data-rung="${i}" type="button">+ Add to slip</button></div></article>`).join('')}</div>` : '<div class="empty-card">No rungs available for this market.</div>';
    document.querySelectorAll('[data-rung-chart]').forEach(b => b.onclick = () => {
      const r = rungs[+b.dataset.rungChart];
      openPropDetail({ Sport: app.sport, EventId: g.event_id, Player: d.player, Market: d.market, Matchup: `${g.away_abbr} @ ${g.home_abbr}`, Source: r.source, 'Alt Line Pick': `Over ${r.line} ${d.market}`, 'Hit Prob %': r.hit_prob, 'EV Edge %': r.ev_edge });
    });
    document.querySelectorAll('[data-rung]').forEach(b => b.onclick = () => {
      const r = rungs[+b.dataset.rung];
      app.slip.push({ pick: `${d.player} — Over ${r.line} ${d.market}`, sport: app.sport, matchup: `${g.away_abbr} @ ${g.home_abbr}`, am_odds: r.odds, dec_odds: r.decimal, hit_prob: r.hit_prob, source: r.source, projection_source: 'Player Ladder (same engine as Find Props)', snapshot_age: d.note });
      renderSlip(); openSlipDrawer(); toast('Rung added to slip');
    });
  } catch (e) { $('#ladder-body').innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}

function init() {
  $('#sport-list').innerHTML = sports.map(s => `<button class="sport-btn ${s === app.sport ? 'active' : ''}" data-sport="${s}">${s === 'CBB' ? 'NCAAB' : s === 'CFB' ? 'NCAAF' : s}</button>`).join('');
  document.querySelectorAll('[data-sport]').forEach(b => b.onclick = () => {
    app.sport = b.dataset.sport;
    $('#league-metric').textContent = app.sport;
    document.querySelectorAll('#sport-list .sport-btn').forEach(x => x.classList.toggle('active', x.dataset.sport === app.sport));
    const findMax = $('#find-max');
    if (findMax) { findMax.value = app.sport === 'NFL' ? '800' : '-250'; }
    loadGames();
    loadOddsStatus();
  });
  document.querySelectorAll('[data-page]').forEach(b => b.onclick = () => showPage(b.dataset.page));
  $('#x-auth-test').onclick = testXSession;
  $('#refresh-games').onclick = loadGames;
  $('#clear-slip').onclick = () => { app.slip = []; renderSlip(); toast('Bet slip cleared'); };
  const dc = $('#drawer-clear-slip'); if (dc) dc.onclick = () => { app.slip = []; renderSlip(); toast('Bet slip cleared'); };
  $('#refresh-performance').onclick = () => loadPerformance(true);
  $('#close-slip-drawer').onclick = closeSlipDrawer; $('#slip-dock').onclick = openSlipDrawer;
  $('#drawer-full-slip').onclick = () => { closeSlipDrawer(); showPage('slip'); };
  $('#pull-lines').onclick = pullLines; $('#find-props').onclick = findProps; $('#build-parlay').onclick = buildParlay; $('#load-all-props').onclick = loadAllProps;
  const gPull = $('#global-pull-lines'); if (gPull) gPull.onclick = openPullPicker;
  document.querySelectorAll('[data-close-pull]').forEach(x => x.onclick = closePullPicker);
  const ppConfirm = $('#pp-confirm-pull'); if (ppConfirm) ppConfirm.onclick = executePullPicker;
  const ppTG = $('#pp-toggle-games'); if (ppTG) ppTG.onclick = () => {
    const boxes = [...document.querySelectorAll('.pp-game')], s = boxes.some(x => !x.checked);
    boxes.forEach(x => x.checked = s); ppTG.textContent = s ? 'Clear all' : 'Select all'; updatePullCostPill();
  };
  const ppTM = $('#pp-toggle-markets'); if (ppTM) ppTM.onclick = () => {
    const boxes = [...document.querySelectorAll('.pp-market')], s = boxes.some(x => !x.checked);
    boxes.forEach(x => x.checked = s); ppTM.textContent = s ? 'Clear all' : 'Select all'; updatePullCostPill();
  };
  const gWatch = $('#global-watch-pill'); if (gWatch) gWatch.onclick = () => showPage('performance');
  const gPre = $('#global-pretip-check'); if (gPre) gPre.onclick = runPretipCheck;
  const bkSave = $('#bk-save'); if (bkSave) bkSave.onclick = saveBankrollConfig;
  const simSgpBtn = $('#sim-slip-sgp'); if (simSgpBtn) simSgpBtn.onclick = simulateSlipSgp;
  const wpRun = $('#wp-run'); if (wpRun) wpRun.onclick = loadWeeklyPlanner;
  document.querySelectorAll('.wp-sport').forEach(cb => cb.onchange = renderWpMarkets);
  const wpToggleM = $('#wp-toggle-markets');
  if (wpToggleM) wpToggleM.onclick = () => {
    const boxes = [...document.querySelectorAll('.wp-market')], shouldSelect = boxes.some(x => !x.checked);
    boxes.forEach(x => x.checked = shouldSelect);
    wpToggleM.textContent = shouldSelect ? 'Clear all' : 'Select all';
  };
  renderWpMarkets();
  document.querySelectorAll('[data-wp-preset]').forEach(btn => {
    btn.onclick = () => {
      const [mn, mx] = btn.dataset.wpPreset.split(',').map(Number);
      if ($('#wp-min-odds')) $('#wp-min-odds').value = mn;
      if ($('#wp-max-odds')) $('#wp-max-odds').value = mx;
      document.querySelectorAll('[data-wp-preset]').forEach(x => x.classList.toggle('active', x === btn));
    };
  });
  const runLocksBtn = $('#run-locks'); if (runLocksBtn) runLocksBtn.onclick = runLockFinder;
  setupLockControls();
  setupParlayControls();
  $('#refresh-top').onclick = loadTop; $('#refresh-scripts').onclick = loadScripts;
  const rNfl = $('#refresh-nfl'); if (rNfl) rNfl.onclick = loadNfl;
  $('#refresh-ladder').onclick = loadLadderPlayers; $('#run-ladder').onclick = renderLadder;
  checkBackendHealth();
  loadBankrollConfig();
  loadGames(); loadOddsStatus(); loadXAuthStatus();
}

function setupLockControls() {
  document.querySelectorAll('[data-odds-preset]').forEach(btn => {
    btn.onclick = () => {
      const [mn, mx] = btn.dataset.oddsPreset.split(',').map(Number);
      $('#lock-min').value = mn;
      $('#lock-max').value = mx;
      document.querySelectorAll('[data-odds-preset]').forEach(x => x.classList.toggle('active', x === btn));
    };
  });
  const search = $('#lock-search');
  if (search) search.oninput = () => { app.lockSearch = search.value.trim().toLowerCase(); if (app.lockData) renderLockPicks(app.lockData); };
  const sortSel = $('#lock-sort');
  if (sortSel) sortSel.onchange = () => { app.lockSort = sortSel.value; if (app.lockData) renderLockPicks(app.lockData); };
  document.querySelectorAll('[data-lock-filter]').forEach(btn => {
    btn.onclick = () => {
      app.lockFilter = btn.dataset.lockFilter;
      document.querySelectorAll('[data-lock-filter]').forEach(x => x.classList.toggle('active', x === btn));
      if (app.lockData) renderLockPicks(app.lockData);
    };
  });
}

function renderXAuthStatus(status) {
  const message = $('#x-auth-message');
  message.textContent = status.message || 'X session status unavailable.';
}
async function loadXAuthStatus() {
  try { renderXAuthStatus(await api('/api/x/auth/status')); }
  catch (e) { $('#x-auth-message').textContent = e.message; }
}
async function testXSession() {
  const button = $('#x-auth-test'); button.disabled = true;
  $('#x-auth-message').textContent = 'Testing the saved X session…';
  try { renderXAuthStatus(await api('/api/x/auth/test', { method: 'POST', body: '{}' })); }
  catch (e) { $('#x-auth-message').textContent = e.message; }
  finally { button.disabled = false; }
}
function setupParlayControls() {
  const mode = $('#parlay-leg-mode'), format = $('#parlay-odds-format');
  if (!mode || !format) return;
  const update = () => {
    const exact = mode.value === 'exact';
    $('#parlay-leg-wrap').classList.toggle('hidden', !exact);
    $('#parlay-auto-wrap').classList.toggle('hidden', exact);
    const decimal = format.value === 'decimal';
    $('#parlay-decimal-wrap').classList.toggle('hidden', !decimal);
    $('#parlay-american-wrap').classList.toggle('hidden', decimal);
  };
  mode.onchange = update; format.onchange = update; update();
  document.querySelectorAll('[data-close-detail]').forEach(x => x.onclick = closePropDetail);
}
const PAGE_TITLES = {
  research: "Today's Board", locks: "Lock Finder · 7-Gate Brain", planner: "Weekly Odds & Payout Planner",
  props: "Props & Parlays", 'all-props': "All Props Board", top: "Top Game Plays",
  matchups: "Matchup Simulator", scripts: "Game Scripts", explorer: "Player Explorer",
  ladder: "Player Ladder", slip: "Bet Slip & SGP Copula", performance: "Live Tracker & Model Accuracy",
};
function showPage(p) {
  document.querySelectorAll('[data-page]').forEach(x => x.classList.toggle('active', x.dataset.page === p));
  document.querySelectorAll('.page').forEach(x => x.classList.toggle('active', x.id === p));
  const titleEl = $('#topbar-page-title');
  if (titleEl) titleEl.textContent = PAGE_TITLES[p] || 'Apex Quant';
  if (p === 'slip') closeSlipDrawer();
  if (p === 'slip') renderSlip();
  if (performanceTimer) { clearInterval(performanceTimer); performanceTimer = null; }
  if (p === 'performance') { loadPerformance(); performanceTimer = setInterval(() => loadPerformance(), 30000); }
  if (p === 'top') loadTop();
  if (p === 'planner' && !app.weeklyLoaded) loadWeeklyPlanner();
  if (p === 'scripts') loadScripts();
  if (p === 'nfl') loadNfl();
  if (p === 'explorer') loadExplorer();
  if (p === 'ladder') setupLadder();
}
async function loadGames() {
  $('#games').innerHTML = '<div class="empty">Loading the slate…</div>';
  try {
    const d = await api(`/api/games?sport=${app.sport}`);
    app.games = d.games || [];
    $('#games-count').textContent = app.games.length;
    $('#games').innerHTML = app.games.length ? app.games.map((g, i) => `<button class="game-card" data-game="${i}"><div class="game-time">${esc(g.start_time || g.state || 'Upcoming')} · ${esc(g.away_record || '')} — ${esc(g.home_record || '')}</div><div class="teams"><span><span class="team-abbr">${esc(g.away_abbr)}</span> ${esc(g.away_name)}</span><span class="versus">AT</span><span><span class="team-abbr">${esc(g.home_abbr)}</span> ${esc(g.home_name)}</span></div><div class="game-meta">${g.spread != null ? `Spread ${esc(g.spread)} · ` : ''}${g.over_under != null ? `Total ${esc(g.over_under)}` : 'Select to analyze players'}</div></button>`).join('') : '<div class="empty-card">No games found for this league today.</div>';
    document.querySelectorAll('[data-game]').forEach(b => b.onclick = () => analyze(app.games[+b.dataset.game], b));
    setupMatchups(); setupExplorer(); setupPropSelections(); setupAllProps(); setupLocks();
  } catch (e) { $('#games').innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}
async function loadOddsStatus() {
  try {
    const d = await api('/api/odds/status');
    const label = `FanDuel: ${d.last_pulled || 'not pulled'} · Credits ${d.remaining ?? 'unknown'}`;
    $('#odds-status').textContent = label;
    const gp = $('#global-odds-pill'); if (gp) gp.textContent = label;
  } catch (e) {
    $('#odds-status').textContent = 'FanDuel status unavailable';
    const gp = $('#global-odds-pill'); if (gp) gp.textContent = 'FanDuel status unavailable';
  }
}
function openPullPicker() {
  const modal = $('#pull-picker-modal');
  if (!modal) return pullAllSlateLines();
  const games = app.games || [];
  if (!games.length) { toast('No games on slate to pull lines for'); return; }
  const markets = propMarkets();
  $('#pp-game-list').innerHTML = games.map(g => `<label class="prop-game-check"><input type="checkbox" class="pp-game" value="${esc(g.event_id)}" checked> <span><b>${esc(g.away_abbr)} @ ${esc(g.home_abbr)}</b><small>${esc(g.start_time || 'Upcoming')}</small></span></label>`).join('');
  $('#pp-market-list').innerHTML = markets.length
    ? markets.map(m => `<label class="prop-market-check"><input type="checkbox" class="pp-market" value="${esc(m)}" ${m === '3-Pointers Made' ? '' : 'checked'}> ${esc(m)}</label>`).join('')
    : '<div class="muted">Standard league markets will be pulled.</div>';
  document.querySelectorAll('.pp-game, .pp-market').forEach(el => el.onchange = updatePullCostPill);
  updatePullCostPill();
  modal.classList.add('open'); modal.setAttribute('aria-hidden', 'false'); document.body.classList.add('detail-lock');
}
function closePullPicker() {
  const modal = $('#pull-picker-modal');
  if (!modal) return;
  modal.classList.remove('open'); modal.setAttribute('aria-hidden', 'true'); document.body.classList.remove('detail-lock');
}
function updatePullCostPill() {
  const gCnt = document.querySelectorAll('.pp-game:checked').length;
  const mCnt = document.querySelectorAll('.pp-market:checked').length;
  const pill = $('#pp-cost-pill');
  if (pill) pill.textContent = `${app.sport}: ${gCnt} game(s) × ${mCnt} market(s) (~${Math.max(1, gCnt * Math.max(1, mCnt))}–${Math.max(1, gCnt * Math.max(1, mCnt) * 2)} credits)`;
}
async function executePullPicker() {
  const ids = [...document.querySelectorAll('.pp-game:checked')].map(x => x.value);
  const markets = [...document.querySelectorAll('.pp-market:checked')].map(x => x.value);
  if (!ids.length) { toast('Select at least one game'); return; }
  const btn = $('#pp-confirm-pull');
  if (btn) { btn.disabled = true; btn.textContent = 'Pulling…'; }
  try {
    const d = await api('/api/pull-lines', {
      method: 'POST',
      body: JSON.stringify({ sport: app.sport, event_ids: ids, markets, include_threes: markets.includes('3-Pointers Made') }),
    });
    toast(d.message || (d.ok ? 'Selected lines pulled!' : 'Pull failed'));
    await loadOddsStatus();
    closePullPicker();
  } catch (e) { toast(e.message); }
  finally { if (btn) { btn.disabled = false; btn.textContent = '⚡ Pull Selected Lines'; } }
}

async function pullAllSlateLines() {
  const checked = [...document.querySelectorAll('.lock-game:checked, .prop-game:checked')].map(x => x.value);
  const ids = [...new Set(checked.length ? checked : (app.games || []).map(g => String(g.event_id)))];
  if (!ids.length) { toast('No games on slate to pull lines for'); return; }
  const btn = $('#global-pull-lines');
  if (btn) { btn.disabled = true; btn.textContent = 'Pulling…'; }
  try {
    const d = await api('/api/pull-lines', { method: 'POST', body: JSON.stringify({ sport: app.sport, event_ids: ids, include_threes: true }) });
    toast(d.message || (d.ok ? 'Live lines pulled' : 'Pull failed'));
    await loadOddsStatus();
  } catch (e) {
    toast(e.message);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = '⚡ Pull Live Lines'; }
  }
}

function propMarkets() {
  if (app.sport === 'NFL') return ['Passing Yards', 'Receiving Yards', 'Rushing Yards', 'Receptions', 'Pass + Rush Yards', 'Rush Attempts', 'Pass Completions', 'Pass Attempts'];
  if (app.sport === 'NBA' || app.sport === 'CBB') return ['Points', 'Rebounds', 'Assists', '3-Pointers Made', 'PR', 'PA', 'PRA', 'RA'];
  if (app.sport === 'NHL') return ['Shots on Goal', 'Points', 'Goals'];
  return [];
}
function setupPropSelections() {
  const games = $('#prop-game-list');
  if (!app.games.length) { games.innerHTML = '<div class="empty-card">No games found for this league today.</div>'; $('#prop-market-list').innerHTML = ''; return; }
  games.innerHTML = `<label class="prop-game-check"><input type="checkbox" class="prop-game-all"> <span><b>Select all games</b></span></label>` + app.games.map(g => `<label class="prop-game-check"><input type="checkbox" class="prop-game" value="${esc(g.event_id)}" checked> <span><b>${esc(g.away_abbr)} @ ${esc(g.home_abbr)}</b><small>${esc(g.start_time || g.state || 'Upcoming')}</small></span></label>`).join('');
  const markets = propMarkets();
  $('#prop-market-list').innerHTML = markets.length ? markets.map(m => `<label class="prop-market-check"><input type="checkbox" class="prop-market" value="${esc(m)}" checked> ${esc(m)}</label>`).join('') : '<div class="muted">Player markets are not modeled for this league.</div>';
  $('#select-all-prop-games').onclick = () => {
    const boxes = [...document.querySelectorAll('.prop-game')], shouldSelect = boxes.some(x => !x.checked);
    boxes.forEach(x => x.checked = shouldSelect);
    $('#select-all-prop-games').textContent = shouldSelect ? 'Clear all' : 'Select all';
  };
  $('#select-all-prop-markets').onclick = () => {
    const boxes = [...document.querySelectorAll('.prop-market')], shouldSelect = boxes.some(x => !x.checked);
    boxes.forEach(x => x.checked = shouldSelect);
    $('#select-all-prop-markets').textContent = shouldSelect ? 'Clear all' : 'Select all';
  };
  document.querySelectorAll('.prop-game').forEach(x => x.onchange = () => {
    const boxes = [...document.querySelectorAll('.prop-game')];
    $('#select-all-prop-games').textContent = boxes.every(x => x.checked) ? 'Clear all' : 'Select all';
  });
  document.querySelectorAll('.prop-market').forEach(x => x.onchange = () => {
    const boxes = [...document.querySelectorAll('.prop-market')];
    $('#select-all-prop-markets').textContent = boxes.every(x => x.checked) ? 'Clear all' : 'Select all';
  });
}
function selectedPropGameIds() { return [...document.querySelectorAll('.prop-game:checked')].map(x => x.value); }
function selectedPropMarkets() { return [...document.querySelectorAll('.prop-market:checked')].map(x => x.value); }

function setupAllProps() {
  const games = $('#all-prop-game-list'), markets = $('#all-prop-market-list');
  games.innerHTML = app.games.length ? app.games.map(g => `<label class="prop-game-check"><input type="checkbox" class="all-prop-game" value="${esc(g.event_id)}" checked><span><b>${esc(g.away_abbr)} @ ${esc(g.home_abbr)}</b><small>${esc(g.start_time || g.state || 'Upcoming')}</small></span></label>`).join('') : '<div class="empty-card">No games available.</div>';
  const options = propMarkets();
  markets.innerHTML = options.length ? options.map(m => `<label class="prop-market-check"><input type="checkbox" class="all-prop-market" value="${esc(m)}" checked> ${esc(m)}</label>`).join('') : '<div class="muted">Player markets are not modeled for this league.</div>';
  $('#all-prop-select-games').textContent = 'Clear all';
  $('#all-prop-select-games').onclick = () => {
    const boxes = [...document.querySelectorAll('.all-prop-game')], select = boxes.some(x => !x.checked);
    boxes.forEach(x => x.checked = select); $('#all-prop-select-games').textContent = select ? 'Clear all' : 'Select all';
  };
  $('#all-prop-select-markets').textContent = 'Clear all';
  $('#all-prop-select-markets').onclick = () => {
    const boxes = [...document.querySelectorAll('.all-prop-market')], select = boxes.some(x => !x.checked);
    boxes.forEach(x => x.checked = select); $('#all-prop-select-markets').textContent = select ? 'Clear all' : 'Select all';
  };
}

function setupLocks() {
  const games = $('#lock-game-list'), markets = $('#lock-market-list');
  if (!games || !markets) return;
  games.innerHTML = app.games.length ? app.games.map(g => `<label class="prop-game-check"><input type="checkbox" class="lock-game" value="${esc(g.event_id)}" checked><span><b>${esc(g.away_abbr)} @ ${esc(g.home_abbr)}</b><small>${esc(g.start_time || g.state || 'Upcoming')}</small></span></label>`).join('') : '<div class="empty-card">No games available.</div>';
  const options = propMarkets();
  markets.innerHTML = options.length ? options.map(m => `<label class="prop-market-check"><input type="checkbox" class="lock-market" value="${esc(m)}" checked> ${esc(m)}</label>`).join('') : '<div class="muted">Game lines only for this league.</div>';
  const gBtn = $('#lock-select-games'), mBtn = $('#lock-select-markets');
  if (gBtn) gBtn.onclick = () => { const boxes = [...document.querySelectorAll('.lock-game')], sel = boxes.some(x => !x.checked); boxes.forEach(x => x.checked = sel); gBtn.textContent = sel ? 'Clear all' : 'Select all'; };
  if (mBtn) mBtn.onclick = () => { const boxes = [...document.querySelectorAll('.lock-market')], sel = boxes.some(x => !x.checked); boxes.forEach(x => x.checked = sel); mBtn.textContent = sel ? 'Clear all' : 'Select all'; };
}

async function runLockFinder() {
  const eventIds = [...document.querySelectorAll('.lock-game:checked')].map(x => x.value);
  const markets = [...document.querySelectorAll('.lock-market:checked')].map(x => x.value);
  if (!eventIds.length) { $('#locks-status').textContent = 'Select at least one game.'; return; }
  const minOdds = Number($('#lock-min').value), maxOdds = Number($('#lock-max').value), limit = Number($('#lock-limit').value) || 15;
  if (!Number.isFinite(minOdds) || !Number.isFinite(maxOdds)) { $('#locks-status').textContent = 'Enter valid min and max American odds.'; return; }
  const btn = $('#run-locks');
  if (btn) { btn.disabled = true; btn.textContent = 'Running 7-Gate Context Brain…'; }
  $('#locks-status').textContent = 'Evaluating teammate synergy, DvP, H2H, rest/pace, weather, goalies & 25k coupled simulations…';
  $('#locks-output').innerHTML = '<div class="empty">Analyzing all matchups and props…</div>';
  try {
    const d = await api('/api/lock-picks', {
      method: 'POST',
      body: JSON.stringify({
        sport: app.sport, event_ids: eventIds, markets, min_odds: minOdds, max_odds: maxOdds, limit,
        include_props: $('#lock-inc-props').checked, include_game_picks: $('#lock-inc-games').checked,
        live_only: $('#lock-live-only').checked,
      }),
    });
    app.lockData = d;
    $('#lock-toolbar').classList.remove('hidden');
    renderLockPicks(d);
  } catch (e) {
    $('#locks-status').textContent = '';
    $('#locks-output').innerHTML = `<div class="empty-card">${esc(e.message)}</div>`;
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = 'Run 7-Gate Lock Brain'; }
  }
}

function renderLockPicks(data) {
  const rawPicks = data.picks || [];
  let picks = rawPicks.filter(p => {
    if (app.lockFilter === 'tier1' && !String(p.tier || '').includes('Tier 1')) return false;
    if (app.lockFilter === 'tier2' && !String(p.tier || '').includes('Tier 2')) return false;
    if (app.lockFilter === 'prop' && p.category !== 'Player Prop') return false;
    if (app.lockFilter === 'game' && p.category !== 'Game Line') return false;
    if (app.lockSearch) {
      const hay = `${p.pick} ${p.matchup} ${p.market} ${p.target}`.toLowerCase();
      if (!hay.includes(app.lockSearch)) return false;
    }
    return true;
  });
  picks = [...picks].sort((a, b) => {
    if (app.lockSort === 'prob') return (b.hit_prob_pct || 0) - (a.hit_prob_pct || 0);
    if (app.lockSort === 'ev') return (b.ev_edge_pct || 0) - (a.ev_edge_pct || 0);
    if (app.lockSort === 'odds') return (b.decimal_odds || 0) - (a.decimal_odds || 0);
    return (b.lock_score || 0) - (a.lock_score || 0);
  });

  $('#locks-status').textContent = `${data.summary || ''} · Showing ${picks.length} of ${rawPicks.length} picks`;
  if (data.bankroll_summary) {
    const bs = data.bankroll_summary;
    const pill = $('#bankroll-summary-pill');
    if (pill) pill.textContent = `Bankroll: $${Number(bs.bankroll).toFixed(0)} · Slate Stake $${Number(bs.total_recommended_stake).toFixed(2)} (${bs.total_exposure_pct}% / ${bs.max_daily_exposure_pct}% cap)`;
  }
  renderSgpStacks(data.sgp_stacks || []);
  if (!picks.length) {
    $('#locks-output').innerHTML = '<div class="empty-card">No picks matched your current filters and safety gates. Try another odds preset, adjust filter pills, or uncheck Live/Snapshot lines only.</div>';
    return;
  }

  const gateLabels = [
    ['odds_in_range', 'Odds'],
    ['positive_edge_or_elite_floor', '+EV/Floor'],
    ['floor_distribution_clear', 'P20/Form'],
    ['availability_and_minutes_safe', 'Mins Safe'],
    ['script_blowout_weather_safe', 'Script/Wx'],
    ['real_data_backed', 'Real Logs'],
    ['context_alignment', 'Context'],
  ];

  $('#locks-output').innerHTML = picks.map((p, i) => {
    const isT1 = String(p.tier || '').includes('Tier 1'), isT2 = String(p.tier || '').includes('Tier 2');
    const tierCls = isT1 ? 'tier1' : (isT2 ? 'tier2' : 'tier3');
    const cardCls = isT1 ? 'tier1-card' : (isT2 ? 'tier2-card' : '');
    const signedAm = Number(p.american_odds) > 0 ? `+${p.american_odds}` : String(p.american_odds);
    const reasons = (p.reasons || []).map(r => `<li>${esc(r)}</li>`).join('');
    const risks = (p.risk_flags || []).length ? `<div class="risk-note">Watch: ${esc(p.risk_flags.join(' | '))}</div>` : '';
    const gatesHtml = gateLabels.map(([k, lbl]) => {
      const ok = !p.gates || p.gates[k] !== false;
      return `<span class="gate-pill ${ok ? '' : 'warn'}">${ok ? '✓' : '!'} ${esc(lbl)}</span>`;
    }).join('');
    const floorVal = p.p20 != null ? `${p.p20}` : `${p.median ?? '—'}`;
    return `<article class="result-card lock-card ${cardCls}">
      <div class="lock-head">
        <span class="lock-tier ${tierCls}">${esc(p.tier)}</span>
        <div class="lock-score-wrap">
          <div class="brain-meter"><i style="width:${Math.min(100, Math.max(0, Number(p.lock_score || 0)))}%"></i></div>
          <span class="lock-score">${esc(p.lock_score)}/100</span>
        </div>
      </div>
      <div class="eyebrow">${esc(p.category)} · ${esc(p.matchup)} · ${esc(signedAm)} (${Number(p.decimal_odds).toFixed(2)}x)</div>
      <h3>${esc(p.pick)}</h3>
      <div class="lock-kpi-strip">
        <div class="lock-kpi"><span>Win Prob</span><b class="pos">${esc(p.hit_prob_pct)}%</b></div>
        <div class="lock-kpi"><span>EV / Kelly</span><b class="${Number(p.ev_edge_pct) >= 0 ? 'pos' : ''}">${Number(p.ev_edge_pct) > 0 ? '+' : ''}${esc(p.ev_edge_pct)}% · ${esc(p.kelly_pct)}%</b></div>
        <div class="lock-kpi"><span>Projection</span><b>${esc(p.projection ?? '—')}</b></div>
        <div class="lock-kpi"><span>${p.p20 != null ? 'P20 Floor' : 'Fair Line'}</span><b>${esc(floorVal)}</b></div>
      </div>
      <div class="gate-pills">${gatesHtml}</div>
      ${p.sizing ? `<div class="stake-pill">Stake: $${Number(p.sizing.recommended_stake).toFixed(2)} (${p.sizing.stake_units}u · ${p.sizing.stake_pct}% BR) · ${esc(p.sizing.guardrail_note)}</div>` : ''}
      <ul class="reason-list">${reasons}</ul>
      ${risks}
      <div class="muted">Source: ${esc(p.source)} · Implied ${esc(p.implied_prob_pct)}%</div>
      <div class="candidate-actions">${p.category === 'Player Prop' ? `<button class="button quiet lock-detail" data-lock-detail="${i}" type="button">View full analysis</button>` : '<span></span>'}<button class="add-btn lock-add" data-lock-add="${i}" type="button">+ Add to slip</button></div>
    </article>`;
  }).join('');

  document.querySelectorAll('.lock-add').forEach(b => b.onclick = () => {
    const p = picks[+b.dataset.lockAdd];
    app.slip.push({ pick: p.pick, sport: p.sport, matchup: p.matchup, am_odds: p.american_odds, dec_odds: p.decimal_odds, hit_prob: p.hit_prob_pct, source: p.source, projection_source: '7-Gate Context Brain', snapshot_age: 'Current' });
    renderSlip(); openSlipDrawer(); toast('Lock Brain pick added to slip');
  });
  document.querySelectorAll('.lock-detail').forEach(b => b.onclick = () => {
    const p = picks[+b.dataset.lockDetail];
    openPropDetail({ Player: p.target, Market: p.market, Matchup: p.matchup, Source: p.source, 'Alt Line Pick': `${p.side} ${p.line} ${p.market}`, 'Hit Prob %': p.hit_prob_pct, 'EV Edge %': p.ev_edge_pct });
  });
}

async function loadAllProps() {
  const eventIds = [...document.querySelectorAll('.all-prop-game:checked')].map(x => x.value);
  const markets = [...document.querySelectorAll('.all-prop-market:checked')].map(x => x.value);
  if (!eventIds.length) { $('#all-props-status').textContent = 'Select at least one game.'; return; }
  if (!markets.length) { $('#all-props-status').textContent = 'Select at least one market.'; return; }
  const min = Number($('#all-props-min').value), max = Number($('#all-props-max').value);
  if (!Number.isFinite(min) || !Number.isFinite(max)) { $('#all-props-status').textContent = 'Enter valid minimum and maximum odds.'; return; }
  $('#all-props-status').textContent = 'Analyzing all pulled player lines…';
  $('#all-props-output').innerHTML = '<div class="empty">Loading full prop board…</div>';
  try {
    const d = await api('/api/all-props', { method: 'POST', body: JSON.stringify({ sport: app.sport, event_ids: eventIds, markets, min_odds: min, max_odds: max }) });
    renderAllProps(d.props || []);
  } catch (e) { $('#all-props-status').textContent = ''; $('#all-props-output').innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}
function renderAllProps(rows) {
  $('#all-props-status').textContent = `${rows.length} lines · ranked by model edge (simulated hit probability minus implied probability).`;
  if (!rows.length) { $('#all-props-output').innerHTML = '<div class="empty-card">No pulled lines match these games, markets, and odds. Pull or refresh the snapshot, or widen the odds range.</div>'; return; }
  const signedOdds = value => `${Number(value) > 0 ? '+' : ''}${Number(value)}`;
  $('#all-props-output').innerHTML = `<div class="table-wrap all-props-table"><table><thead><tr><th>Matchup</th><th>Player / line</th><th>Market</th><th>Odds</th><th>Sim hit</th><th>Implied</th><th>Model edge</th><th>Projection</th><th>L10 avg / hit</th><th>Form</th><th>Details</th></tr></thead><tbody>${rows.map((p, i) => `<tr><td>${esc(p.Game)}</td><td><b>${esc(p.Player)}</b><br>${esc(p.Pick)}</td><td>${esc(p.Market)}</td><td>${esc(signedOdds(p.Odds))} · ${Number(p.Decimal).toFixed(2)}x</td><td>${Number(p['Hit Prob %']).toFixed(1)}%</td><td>${Number(p['Implied Prob %']).toFixed(1)}%</td><td class="${Number(p['Model Edge %']) >= 0 ? 'edge-positive' : 'edge-negative'}">${Number(p['Model Edge %']) > 0 ? '+' : ''}${Number(p['Model Edge %']).toFixed(1)}%</td><td>${Number(p.Projection).toFixed(1)}${p['Projected Minutes'] != null ? `<br><small>${Number(p['Projected Minutes']).toFixed(1)} MIN</small>` : ''}</td><td>${p['L10 Average'] == null ? 'No logs' : `${Number(p['L10 Average']).toFixed(1)} / ${p['L10 Hit %'] == null ? '—' : `${Number(p['L10 Hit %']).toFixed(0)}%`}`}</td><td>${esc(p['Recent Form'])}</td><td><small>${esc(p['Projection Source'])}<br>${esc(p['Snapshot Status'])} · ${esc(p['Snapshot Age'])}<br>${esc(p.Book)}</small><div style="display:flex;gap:6px;margin-top:6px"><button class="chart-mini-btn" data-all-prop-chart="${i}" type="button">📊 Chart</button><button class="add-btn all-props-add" data-all-prop="${i}" type="button">+ Slip</button></div></td></tr>`).join('')}</tbody></table></div>`;
  document.querySelectorAll('[data-all-prop-chart]').forEach(button => button.onclick = () => {
    const p = rows[Number(button.dataset.allPropChart)];
    openPropDetail({ Sport: p.Sport || app.sport, EventId: p['Event ID'] || '', Player: p.Player, Market: p.Market, Matchup: p.Game, Source: p.Book, 'Alt Line Pick': p.Pick, 'Hit Prob %': p['Hit Prob %'], 'EV Edge %': p['Model Edge %'] });
  });
  document.querySelectorAll('[data-all-prop]').forEach(button => button.onclick = () => {
    const p = rows[Number(button.dataset.allProp)];
    app.slip.push({ pick: `${p.Player} — ${p.Pick}`, sport: p.Sport, matchup: p.Game, am_odds: p.Odds, dec_odds: p.Decimal, hit_prob: p['Hit Prob %'], source: p.Book, projection_source: p['Projection Source'], snapshot_age: `${p['Snapshot Status']} · ${p['Snapshot Age']}` });
    renderSlip(); openSlipDrawer(); toast('Prop line added to slip');
  });
}
async function analyze(g, button) {
  app.game = g; if (button) { document.querySelectorAll('.game-card').forEach(c => c.classList.remove('selected')); button.classList.add('selected'); }
  $('#analysis-panel').classList.remove('hidden'); $('#analysis-title').textContent = `${g.away_name} @ ${g.home_name}`; $('#props').innerHTML = '<div class="empty">Running 25,000 coupled simulations…</div>';
  try {
    const d = await api('/api/analyze', { method: 'POST', body: JSON.stringify({ sport: app.sport, event_id: g.event_id }) });
    app.props = d.props || [];
    $('#analysis-note').textContent = `${d.note || ''} · Feed check: ${intelSummary(d.intel_status)} · fetched ${d.intel_fetched_at || 'unknown'}`;
    $('#props').innerHTML = app.props.length ? app.props.map((p, i) => propCard(p, i)).join('') : '<div class="empty-card">No candidates cleared the model filters.</div>';
    document.querySelectorAll('[data-add]').forEach(b => b.onclick = () => addProp(+b.dataset.add));
    document.querySelectorAll('[data-prop-chart]').forEach(b => b.onclick = () => {
      const p = app.props[+b.dataset.propChart];
      if (!p || !app.game) return;
      openPropDetail({ Sport: app.sport, EventId: app.game.event_id, Player: p.player, Market: p.stat_type || p.market, Matchup: `${app.game.away_abbr} @ ${app.game.home_abbr}`, Source: p.line_source || p.source || 'Model', 'Alt Line Pick': p.market, 'Hit Prob %': p.hit_prob, 'EV Edge %': p.ev_edge ?? 0 });
    });
  } catch (e) { $('#props').innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}
function propCard(p, i) {
  const prob = Number(p.hit_prob || 0), proj = Number(p.proj || 0);
  return `<article class="prop-card"><div class="prop-head"><div class="player-name">${esc(p.player)} <span class="muted">${esc(p.team || '')} · ${esc(p.opp || '')}</span></div><span class="pos">${esc(p.pos || p.style || 'PLAYER')}</span></div><div class="prop-market">${esc(p.market)}</div><div class="prop-stats"><div><span>Projection</span><b>${proj.toFixed(1)}</b></div><div><span>L10 hit</span><b>${esc(p.real_l10_hit || '—')}</b></div><div><span>Simulated</span><b>${prob.toFixed(1)}%</b></div></div><div class="prob"><i style="width:${Math.max(0, Math.min(100, prob))}%"></i></div><div class="source">${esc(p.projection_source || p.line_source || 'Source unavailable')}<br>${esc(roleSummary(p))}</div><div class="candidate-actions"><button class="chart-mini-btn" data-prop-chart="${i}" type="button">📊 Chart</button><button class="add-btn" data-add="${i}">+ Add to slip</button></div></article>`;
}
function slipDisplayPick(pick) {
  return String(pick).replace(/\b(PRA|PR|PA|RA|Points|Rebounds|Assists)\b/g, term => ({ PRA: 'PTS+AST+REB', PR: 'PTS+REB', PA: 'PTS+AST', RA: 'REB+AST', Points: 'PTS', Rebounds: 'REB', Assists: 'AST' }[term] || term));
}
function openSlipDrawer() {
  if (!app.slip.length) return;
  const drawer = $('#slip-drawer'); drawer.hidden = false; drawer.classList.add('open'); drawer.setAttribute('aria-hidden', 'false'); $('#slip-dock').hidden = true;
}
function closeSlipDrawer() {
  const drawer = $('#slip-drawer'); drawer.classList.remove('open'); drawer.setAttribute('aria-hidden', 'true');
  if (!app.slip.length) drawer.hidden = true;
  $('#slip-dock').hidden = !app.slip.length;
}
function addProp(i) {
  const p = app.props[i], g = app.game; if (!p || !g) return;
  const pick = `${p.player} — ${p.market}`, matchup = `${g.away_abbr} @ ${g.home_abbr}`;
  if (app.slip.some(x => x.pick === pick && x.matchup === matchup)) { toast('Already in the slip'); openSlipDrawer(); return; }
  const am = Number(p.book_odds || p.over_odds || -110);
  app.slip.push({ pick, sport: app.sport, matchup, am_odds: am, dec_odds: amDec(am), hit_prob: Number(p.hit_prob || 0), source: p.line_source || p.source || 'Model', projection_source: p.projection_source || 'Model estimate', snapshot_age: p.snapshot_info?.age_label || 'Unknown' });
  renderSlip(); openSlipDrawer(); toast('Added to slip');
}
function renderSlip() {
  const body = $('#slip-body'); $('#slip-count').textContent = app.slip.length; $('#nav-slip-count').textContent = app.slip.length;
  const drawer = $('#slip-drawer'), dock = $('#slip-dock'), drawerSummary = $('#slip-drawer-summary');
  $('#drawer-slip-count').textContent = app.slip.length; $('#dock-slip-count').textContent = app.slip.length;
  if (!app.slip.length) {
    body.innerHTML = '<div class="empty-card">Your slip is empty.</div>';
    $('#slip-drawer-items').innerHTML = '';
    if (drawerSummary) drawerSummary.innerHTML = '';
    drawer.hidden = true; drawer.classList.remove('open'); drawer.setAttribute('aria-hidden', 'true'); dock.hidden = true;
    return;
  }
  const dec = app.slip.reduce((v, x) => v * (Number(x.dec_odds) || amDec(x.am_odds)), 1);
  const prob = app.slip.reduce((v, x) => v * (Number(x.hit_prob || 0) / 100), 1) * 100;
  const am = dec >= 2 ? `+${Math.round((dec - 1) * 100)}` : `-${Math.round(100 / (dec - 1))}`;
  if (drawerSummary) {
    drawerSummary.innerHTML = `<div class="drawer-total-row"><span>Combined Total Odds</span><strong>${am} (${dec.toFixed(2)}x)</strong></div><div class="drawer-total-row"><span>Combined Model Hit</span><span>${prob.toFixed(1)}%</span></div><div class="drawer-total-row payout-row"><span>Est. Payout ($25 bet)</span><strong>$${(25 * dec).toFixed(2)}</strong></div>`;
  }
  body.innerHTML = `<div class="slip-list">${app.slip.map((x, i) => `<div class="slip-row"><div><b>${esc(slipDisplayPick(x.pick))}</b><div class="muted">${esc(x.matchup)} · ${esc(x.sport)} · <b>${Number(x.am_odds) > 0 ? '+' : ''}${esc(x.am_odds)}</b> (${Number(x.dec_odds || amDec(x.am_odds)).toFixed(2)}x) · ${Number(x.hit_prob).toFixed(1)}%</div></div><button class="remove" data-remove="${i}" title="Remove selection">×</button></div>`).join('')}</div><div class="slip-summary"><div class="slip-banner"><div><span>Total Combined Odds</span><strong id="slip-total-odds">${am} · ${dec.toFixed(2)}x</strong></div><div><span>Combined Hit Estimate</span><strong>${prob.toFixed(1)}%</strong></div><div><span>Projected Payout</span><strong class="payout" id="slip-payout">$${(25 * dec).toFixed(2)}</strong></div></div><label>Bet type<select id="bet-type" class="field"><option>Parlay</option><option>Straight</option></select></label><label>Wager amount ($)<input id="wager" class="field" type="number" min=".01" step=".01" value="25"></label><label>Sportsbook<input id="book" class="field" value="Paper tracker"></label><button class="primary" id="save-ticket">Save to performance tracker</button><div class="muted">This records a paper/placed ticket; it does not place a wager.</div></div>`;
  const wagerInput = $('#wager');
  if (wagerInput) { wagerInput.oninput = () => { const w = Number(wagerInput.value) || 0; const el = $('#slip-payout'); if (el) el.textContent = '$' + (w * dec).toFixed(2); }; }
  $('#slip-drawer-items').innerHTML = app.slip.map((x, i) => `<article class="drawer-leg"><div class="drawer-leg-top"><span class="drawer-match">${esc(x.matchup)} · ${esc(x.sport)}</span><button class="remove" data-drawer-remove="${i}" aria-label="Remove selection">×</button></div><div class="drawer-pick">${esc(slipDisplayPick(x.pick))}</div><div class="drawer-leg-foot"><span>${Number(x.hit_prob).toFixed(1)}% model estimate</span><b>${Number(x.am_odds) > 0 ? '+' : ''}${esc(x.am_odds)} (${Number(x.dec_odds || amDec(x.am_odds)).toFixed(2)}x)</b></div></article>`).join('');
  dock.hidden = drawer.classList.contains('open');
  document.querySelectorAll('[data-remove],[data-drawer-remove]').forEach(b => b.onclick = () => { const index = b.dataset.remove !== undefined ? Number(b.dataset.remove) : Number(b.dataset.drawerRemove); app.slip.splice(index, 1); renderSlip(); });
  $('#save-ticket').onclick = saveTicket;
}
async function saveTicket() {
  const type = $('#bet-type').value; if (type === 'Straight' && app.slip.length !== 1) { toast('Straight bets need one pick'); return; }
  const dec = app.slip.reduce((v, x) => v * x.dec_odds, 1), prob = app.slip.reduce((v, x) => v * x.hit_prob / 100, 1) * 100;
  const am = dec >= 2 ? `+${Math.round((dec - 1) * 100)}` : `-${Math.round(100 / (dec - 1))}`;
  try { const r = await api('/api/tickets', { method: 'POST', body: JSON.stringify({ legs: app.slip, bet_type: type, wager: +$('#wager').value, total_decimal: dec, total_american: am, combined_hit_probability: prob, sportsbook: $('#book').value }) }); app.slip = []; renderSlip(); toast(`Ticket ${r.ticket_id.slice(0, 8)} saved`); showPage('performance'); } catch (e) { toast(e.message); }
}
async function pullLines() {
  const ids = selectedPropGameIds(); if (!ids.length) { toast('Select at least one game'); return; }
  try {
    $('#pull-result').textContent = 'Pulling snapshot…';
    const d = await api('/api/pull-lines', { method: 'POST', body: JSON.stringify({ sport: app.sport, event_ids: ids, include_threes: $('#pull-threes').checked }) });
    $('#pull-result').textContent = d.message || 'Snapshot updated';
    toast(d.ok ? 'Snapshot pulled' : 'Snapshot failed');
    await loadOddsStatus();
  } catch (e) { $('#pull-result').textContent = e.message; }
}
async function findProps() {
  const ids = selectedPropGameIds(), markets = selectedPropMarkets();
  if (!ids.length) { toast('Select at least one game'); return; }
  $('#props-output').innerHTML = '<div class="empty">Screening props…</div>';
  try {
    const d = await api('/api/find-props', { method: 'POST', body: JSON.stringify({ sport: app.sport, event_ids: ids, markets, min_odds: +$('#find-min').value, max_odds: +$('#find-max').value, limit: +$('#find-limit').value, live_only: $('#find-live').checked, skip_blowouts: $('#find-blowout-shield').checked, max_spread: 10.5 }) });
    renderCandidates(d.picks || []);
  } catch (e) { $('#props-output').innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}
function renderCandidates(rows) {
  const feedNote = rows.length && rows[0]['Intel Sources'] ? `<p class="muted" style="grid-column:1/-1">Feed check: ${esc(intelSummary(rows[0]['Intel Sources']))} · fetched ${esc(rows[0]['Intel Fetched At'] || 'unknown')}</p>` : '';
  $('#props-output').innerHTML = rows.length ? feedNote + rows.map((p, i) => `<article class="result-card candidate-card" data-detail="${i}"><div class="eyebrow">${esc(p.Matchup || '')}</div><h3>${esc(p.Player)} — ${esc(p['Alt Line Pick'])}</h3><div class="result-meta"><b>${esc(p['Book Odds'])}</b><span>${esc(p['Hit Prob %'])}% calibrated hit</span><span>${esc(p['EV Edge %'] ?? 0)}% EV edge</span><span>${esc(p.Source || '')}</span></div><div class="muted">${esc(p.Script || '')} · Projection ${esc(p.Proj || '')} · L5 ${esc(p.L5 || '—')} · L10 ${esc(p.L10 || '—')} · L10 record ${esc(p['Real L10 Hit'] || '—')} · Form ${esc(p.Form || '—')}</div><div class="muted">${esc(roleSummary(p))}</div><div class="candidate-actions"><button class="button quiet detail-btn" data-detail="${i}" type="button">View full analysis</button><button class="add-btn" data-candidate="${i}" type="button">+ Add to slip</button></div></article>`).join('') : '<div class="empty-card">No candidates matched the selected filters. Pull lines or widen the odds range.</div>';
  document.querySelectorAll('[data-candidate]').forEach(b => b.onclick = e => {
    e.stopPropagation();
    const p = rows[+b.dataset.candidate];
    const { am, dec } = extractOdds(p['Book Odds'], p.Decimal);
    app.slip.push({ pick: `${p.Player} — ${p['Alt Line Pick']}`, sport: app.sport, matchup: p.Matchup, am_odds: am, dec_odds: dec, hit_prob: Number(p['Hit Prob %'] || 0), source: p.Source || 'FanDuel', projection_source: p['Projection Source'] || 'Model', snapshot_age: p['Snapshot Age'] || 'Unknown' });
    renderSlip(); openSlipDrawer(); toast('Candidate added');
  });
  document.querySelectorAll('.candidate-card [data-detail],.candidate-card.detail-btn').forEach(b => b.onclick = e => { e.stopPropagation(); openPropDetail(rows[+b.dataset.detail]); });
  document.querySelectorAll('.candidate-card').forEach(c => c.onclick = e => { if (!e.target.closest('button')) openPropDetail(rows[+c.dataset.detail]); });
}
function renderOutlierBarSvg(values, line, isUnder) {
  if (!values || !values.length) return '<div class="muted">No logged game series available.</div>';
  const chronological = [...values].reverse(); // oldest -> newest (left -> right)
  const W = 680, H = 205, padL = 34, padR = 64, padT = 26, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxVal = Math.max(line * 1.25, ...chronological, 1);
  const yOf = v => padT + plotH - (Math.max(0, v) / maxVal) * plotH;
  const lineY = yOf(line);
  const gap = Math.max(6, Math.min(14, plotW / (chronological.length * 4)));
  const barW = Math.max(14, (plotW - gap * (chronological.length - 1)) / chronological.length);

  const gridLines = [0, 0.25, 0.5, 0.75, 1].map(f => {
    const val = maxVal * f, y = yOf(val);
    return `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="rgba(148,163,184,0.12)" stroke-width="1"/><text x="${padL - 6}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10">${val.toFixed(0)}</text>`;
  }).join('');

  const bars = chronological.map((v, i) => {
    const x = padL + i * (barW + gap);
    const y = yOf(v);
    const h = Math.max(3, (padT + plotH) - y);
    const hit = isUnder ? (v < line) : (v > line);
    const fill = hit ? 'url(#barHitGrad)' : 'url(#barMissGrad)';
    const lblColor = hit ? '#6ee7b7' : '#fda4af';
    const gNum = chronological.length - i;
    return `<g>
      <title>Game -${gNum}: ${v.toFixed(1)} (${hit ? 'HIT' : 'MISS'} vs ${line})</title>
      <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" rx="6" fill="${fill}" opacity="0.92"/>
      <text x="${(x + barW / 2).toFixed(1)}" y="${Math.max(12, y - 6).toFixed(1)}" text-anchor="middle" fill="${lblColor}" font-size="11" font-weight="700">${v % 1 === 0 ? v.toFixed(0) : v.toFixed(1)}</text>
      <text x="${(x + barW / 2).toFixed(1)}" y="${H - 8}" text-anchor="middle" fill="#64748b" font-size="10">G-${gNum}</text>
    </g>`;
  }).join('');

  return `<svg class="outlier-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Game log hit chart">
    <defs>
      <linearGradient id="barHitGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#34d399"/><stop offset="100%" stop-color="#059669"/></linearGradient>
      <linearGradient id="barMissGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#fb7185"/><stop offset="100%" stop-color="#be123c"/></linearGradient>
    </defs>
    ${gridLines}
    ${bars}
    <line x1="${padL}" y1="${lineY.toFixed(1)}" x2="${W - padR}" y2="${lineY.toFixed(1)}" stroke="#38bdf8" stroke-width="2" stroke-dasharray="6 4"/>
    <rect x="${W - padR + 4}" y="${(lineY - 10).toFixed(1)}" width="56" height="20" rx="6" fill="#0ea5e9"/>
    <text x="${W - padR + 32}" y="${(lineY + 4).toFixed(1)}" text-anchor="middle" fill="#04121d" font-size="10" font-weight="800">LINE ${line}</text>
  </svg>`;
}

function renderSimDistSvg(hist, line, proj, p20, isUnder) {
  if (!hist || !hist.counts || !hist.counts.length) return '';
  const W = 680, H = 145, padL = 24, padR = 24, padT = 22, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const counts = hist.counts, edges = hist.edges, maxC = Math.max(...counts, 1);
  const lo = hist.min, hi = hist.max, span = Math.max(0.01, hi - lo);
  const xOf = v => padL + Math.max(0, Math.min(1, (v - lo) / span)) * plotW;

  const rects = counts.map((c, i) => {
    const mid = (edges[i] + edges[i + 1]) / 2;
    const x1 = xOf(edges[i]), x2 = xOf(edges[i + 1]);
    const h = (c / maxC) * plotH, y = padT + plotH - h;
    const win = isUnder ? (mid < line) : (mid > line);
    return `<rect x="${x1.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, x2 - x1 - 1.5).toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="${win ? 'rgba(16,185,129,0.58)' : 'rgba(244,63,94,0.42)'}"/>`;
  }).join('');

  const lx = xOf(line), px = xOf(proj), p20x = p20 != null ? xOf(p20) : null;
  return `<div class="outlier-chart-card">
    <div class="outlier-chart-head">
      <div><span class="eyebrow">25,000-TRIAL COUPLED MONTE CARLO DISTRIBUTION</span><h3 style="margin:2px 0 0">Simulated Outcome Density</h3></div>
      <div class="outlier-hit-strip">
        <span class="outlier-hit-pill">Green = Winning Outcomes</span>
        ${p20 != null ? `<span class="outlier-hit-pill">P20 Floor: ${Number(p20).toFixed(1)}</span>` : ''}
      </div>
    </div>
    <svg class="outlier-svg" viewBox="0 0 ${W} ${H}">
      ${rects}
      ${p20x != null ? `<line x1="${p20x.toFixed(1)}" y1="${padT}" x2="${p20x.toFixed(1)}" y2="${padT + plotH}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="3 3"/><text x="${p20x.toFixed(1)}" y="${padT - 5}" text-anchor="middle" fill="#fcd34d" font-size="10" font-weight="700">P20 (${Number(p20).toFixed(1)})</text>` : ''}
      <line x1="${lx.toFixed(1)}" y1="${padT}" x2="${lx.toFixed(1)}" y2="${padT + plotH}" stroke="#38bdf8" stroke-width="2"/>
      <text x="${lx.toFixed(1)}" y="${H - 7}" text-anchor="middle" fill="#7dd3fc" font-size="10" font-weight="800">LINE ${line}</text>
      <line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${padT + plotH}" stroke="#34d399" stroke-width="2" stroke-dasharray="4 3"/>
      <text x="${px.toFixed(1)}" y="${padT - 5}" text-anchor="middle" fill="#6ee7b7" font-size="10" font-weight="800">PROJ ${Number(proj).toFixed(1)}</text>
    </svg>
  </div>`;
}

async function openPropDetail(p) {
  const modal = $('#prop-detail-modal'), content = $('#prop-detail-content');
  modal.classList.add('open'); modal.setAttribute('aria-hidden', 'false'); document.body.classList.add('detail-lock');
  content.innerHTML = '<div class="empty">Loading Outlier-grade player chart &amp; 25k simulation…</div>';
  const pick = String(p['Alt Line Pick'] || ''), match = /(-?\d+(?:\.\d+)?)/.exec(pick);
  const isUnder = pick.toLowerCase().includes('under');
  const reqSport = p.Sport || p.sport || app.sport;
  try {
    const d = await api('/api/prop-detail', { method: 'POST', body: JSON.stringify({ sport: reqSport, date: p.Date || p.date || '', event_id: p.EventId || p.event_id || '', player: p.Player, market: p.Market, matchup: p.Matchup, pick, source: p.Source, line: match ? +match[1] : null }) });
    const lineNum = Number(d.line ?? (match ? +match[1] : d.projection) ?? 0);
    const s15 = d.s15_values || d.l10_values || [];
    const s10 = d.l10_values || s15.slice(0, 10);
    const s5 = d.l5_values || s10.slice(0, 5);
    const hitStats = arr => {
      if (!arr.length) return { hits: 0, total: 0, pct: 0 };
      const hits = arr.filter(v => isUnder ? v < lineNum : v > lineNum).length;
      return { hits, total: arr.length, pct: Math.round((hits / arr.length) * 100) };
    };
    const h5 = hitStats(s5), h10 = hitStats(s10), h15 = hitStats(s15);
    const p20 = d.simulated_p20 ?? d.context_breakdown?.p20;
    const cb = d.context_breakdown;
    const mlh = cb?.ml_hybrid;
    const brainBlock = cb ? `<div class="detail-section"><h3>7-Gate Context Brain &amp; XGBoost Hybrid</h3><div class="detail-stats"><div><span>Teammate Synergy</span><b>${esc(cb.synergy?.label || 'Standard')}</b></div><div><span>Defense vs Position</span><b>${esc(cb.dvp?.label || 'Baseline')}</b></div><div><span>Rest &amp; Pace</span><b>${esc(cb.schedule_pace?.label || 'Normal')}</b></div><div><span>H2H History</span><b>${esc(cb.h2h?.label || 'N/A')}</b></div><div><span>Minutes / Foul Risk</span><b>${esc(cb.minutes_risk?.label || 'Normal')}</b></div><div><span>XGBoost ML Hybrid</span><b>${mlh?.ml_proj != null ? `${mlh.ml_proj} proj${mlh.ml_minutes ? ` · ${mlh.ml_minutes}m` : ''}` : `Net ${esc(cb.net_context_mult ?? 1.0)}x`}</b></div></div></div>` : '';
    const distHtml = renderSimDistSvg(d.sim_histogram, lineNum, d.projection, p20, isUnder);

    content.innerHTML = `<div class="detail-kicker">${esc(reqSport)} · ${esc(d.team || '')} · ${esc(d.position || '')} · ${esc(d.opponent ? 'vs ' + d.opponent : '')}</div><h2>${esc(d.player)} — ${esc(d.market)}</h2>
      <div class="detail-banner"><div><span>Selected line</span><b>${esc(pick || `${lineNum} ${d.market}`)}</b></div><div><span>Projection</span><b>${Number(d.projection).toFixed(1)}</b></div><div><span>Calibrated hit</span><b>${esc(p['Hit Prob %'] ?? (isUnder ? d.simulated_under_hit?.toFixed(1) : d.simulated_over_hit?.toFixed(1)) ?? '—')}%</b></div><div><span>EV edge</span><b>${esc(p['EV Edge %'] ?? 0)}%</b></div></div>
      <div class="outlier-chart-card">
        <div class="outlier-chart-head">
          <div>
            <span class="eyebrow">OUTLIER-STYLE HIT RATE CHART</span>
            <div class="outlier-hit-strip" style="margin-top:6px">
              <span class="outlier-hit-pill ${h5.pct < 60 ? 'low' : ''}">L5: ${h5.hits}/${h5.total} (${h5.pct}%)</span>
              <span class="outlier-hit-pill ${h10.pct < 60 ? 'low' : ''}">L10: ${h10.hits}/${h10.total} (${h10.pct}%)</span>
              <span class="outlier-hit-pill ${h15.pct < 60 ? 'low' : ''}">L15: ${h15.hits}/${h15.total} (${h15.pct}%)</span>
            </div>
          </div>
          <div class="filter-pills">
            <button class="chip-btn" type="button" data-chart-win="5">L5</button>
            <button class="chip-btn active" type="button" data-chart-win="10">L10</button>
            <button class="chip-btn" type="button" data-chart-win="15">L15</button>
          </div>
        </div>
        <div id="outlier-bar-slot">${d.real_logs ? renderOutlierBarSvg(s10, lineNum, isUnder) : '<div class="empty-card">Market-calibrated candidate without matched recent game log series.</div>'}</div>
      </div>
      ${distHtml}
      <div class="detail-grid"><article><span>Sim OVER hit</span><b>${d.simulated_over_hit != null ? d.simulated_over_hit.toFixed(1) + '%' : 'N/A'}</b></article><article><span>Sim UNDER hit</span><b>${d.simulated_under_hit != null ? d.simulated_under_hit.toFixed(1) + '%' : 'N/A'}</b></article><article><span>Simulated median</span><b>${d.simulated_median != null ? d.simulated_median.toFixed(1) : 'N/A'}</b></article><article><span>P20 Floor</span><b>${p20 != null ? Number(p20).toFixed(1) : 'N/A'}</b></article><article><span>L5 / L10 Avg</span><b>${esc(d.l5_average ?? '—')} / ${esc(d.l10_average ?? '—')}</b></article><article><span>Projected minutes</span><b>${d.minutes_projected != null ? Number(d.minutes_projected).toFixed(1) : 'Unavailable'}</b></article></div>
      ${brainBlock}
      <div class="detail-context"><h3>Projection context</h3><p><b>Availability:</b> ${esc(roleSummary(d))} · ${esc(d.availability_source || 'Status source unavailable')}</p><p><b>Projection source:</b> ${esc(d.projection_source)}</p><p><b>Role / splits / H2H:</b> ${esc(d.style || '—')} · ${esc(d.splits || '—')} · ${esc(d.matchup_context || '—')}</p><p><b>Usage/injury:</b> ${esc(d.usage_context || 'Unavailable')}</p></div>`;

    content.querySelectorAll('[data-chart-win]').forEach(btn => btn.onclick = () => {
      content.querySelectorAll('[data-chart-win]').forEach(x => x.classList.toggle('active', x === btn));
      const w = +btn.dataset.chartWin;
      const arr = w === 5 ? s5 : (w === 15 ? s15 : s10);
      const slot = $('#outlier-bar-slot');
      if (slot && d.real_logs) slot.innerHTML = renderOutlierBarSvg(arr, lineNum, isUnder);
    });
  } catch (e) { content.innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}
function closePropDetail() { const modal = $('#prop-detail-modal'); modal.classList.remove('open'); modal.setAttribute('aria-hidden', 'true'); document.body.classList.remove('detail-lock'); }

function addParlayLegToSlip(leg) {
  const { am, dec } = extractOdds(leg['Book Odds'], leg.Decimal);
  const matchup = leg.Matchup || '';
  const pick = `${leg.Player} — ${leg['Alt Line Pick']}`;
  if (app.slip.some(x => x.pick === pick && x.matchup === matchup)) { toast('That parlay leg is already in the slip'); return; }
  app.slip.push({ pick, sport: leg.Sport || app.sport, matchup, am_odds: am, dec_odds: dec, hit_prob: Number(leg['Hit Prob %'] || 0), source: leg.Source || 'FanDuel', projection_source: leg['Projection Source'] || 'Model', snapshot_age: `${leg['Snapshot Status'] || 'Unknown'} · ${leg['Snapshot Age'] || 'Unknown'}` });
  renderSlip(); openSlipDrawer(); toast('Parlay leg added to slip');
}
function renderParlayResult(parlay, targetDecimal, exact) {
  const legs = parlay.legs || [];
  const targetAmerican = targetDecimal >= 2 ? `+${Math.round((targetDecimal - 1) * 100)}` : `-${Math.round(100 / (targetDecimal - 1))}`;
  const cards = legs.map((leg, index) => `<article class="result-card candidate-card parlay-leg-card" data-parlay-detail="${index}">
    <div class="eyebrow">${esc(leg.Matchup || '')} · LEG ${index + 1}</div>
    <h3>${esc(leg.Player)} — ${esc(leg['Alt Line Pick'])}</h3>
    <div class="result-meta"><b>${esc(leg['Book Odds'])}</b><span>${esc(leg['Hit Prob %'])}% hit estimate</span><span>${esc(leg['EV Edge %'] ?? '—')}% EV edge</span><span>${esc(leg.Source || '')}</span></div>
    <div class="muted">${esc(leg.Script || '')} · Projection ${esc(leg.Proj ?? '—')} · L5 ${esc(leg.L5 ?? '—')} · L10 ${esc(leg.L10 ?? '—')} · L10 hit ${esc(leg['Real L10 Hit'] || 'Unavailable')} · Form ${esc(leg.Form || '—')}</div>
    <div class="muted">${esc(roleSummary(leg))}</div>
    <div class="muted">${esc(leg['Projection Source'] || 'Projection source unavailable')} · Snapshot ${esc(leg['Snapshot Status'] || 'Unknown')} (${esc(leg['Snapshot Age'] || 'Unknown')})</div>
    <div class="candidate-actions"><button class="button quiet parlay-detail-btn" data-parlay-detail="${index}" type="button">View full analysis</button><button class="add-btn parlay-add-btn" data-parlay-add="${index}" type="button">+ Add leg</button></div>
  </article>`).join('');
  $('#props-output').innerHTML = `<article class="result-card parlay-card parlay-summary">
    <div class="eyebrow">${exact ? 'EXACT' : 'AUTO'} · ${parlay.leg_count || legs.length}-LEG PARLAY</div>
    <h3>${esc(parlay.total_american || '')} · ${Number(parlay.total_decimal || 0).toFixed(2)}x</h3>
    <div class="parlay-summary-grid"><div><span>Target</span><b>${targetAmerican} · ${targetDecimal.toFixed(2)}x</b></div><div><span>Combined hit estimate</span><b>${esc(parlay.combined_hit_prob ?? '—')}%</b></div><div><span>Probability method</span><b>${esc(parlay.probability_method || 'Independent-leg estimate')}</b></div></div>
    ${parlay.math_note ? `<p class="muted">${esc(parlay.math_note)}</p>` : ''}
    <p class="muted">Each selected leg is shown below. Open any leg for its player performance chart and full simulation details.</p>
    <button class="primary" id="send-parlay">Add all ${legs.length} legs to slip</button>
  </article><div class="parlay-leg-grid">${cards}</div>`;
  document.querySelectorAll('[data-parlay-detail]').forEach(button => button.onclick = e => { e.stopPropagation(); openPropDetail(legs[+button.dataset.parlayDetail]); });
  document.querySelectorAll('[data-parlay-add]').forEach(button => button.onclick = e => { e.stopPropagation(); addParlayLegToSlip(legs[+button.dataset.parlayAdd]); });
  document.querySelectorAll('.parlay-leg-card').forEach(card => card.onclick = e => { if (!e.target.closest('button')) openPropDetail(legs[+card.dataset.parlayDetail]); });
  $('#send-parlay').onclick = () => { legs.forEach(addParlayLegToSlip); renderSlip(); };
}
async function buildParlay() {
  const ids = selectedPropGameIds(), markets = selectedPropMarkets(); if (!ids.length) { toast('Select at least one game'); return; }
  const exact = $('#parlay-leg-mode').value === 'exact';
  let targetDecimal;
  if ($('#parlay-odds-format').value === 'american') {
    const am = +$('#parlay-american').value;
    targetDecimal = am >= 100 ? 1 + (am / 100) : 1 + (100 / Math.abs(am || 100));
  } else targetDecimal = +$('#parlay-target').value;
  const legCount = exact ? +$('#parlay-legs').value : 25;
  $('#props-output').innerHTML = '<div class="empty">Building parlay…</div>';
  try {
    const d = await api('/api/build-parlay', { method: 'POST', body: JSON.stringify({ sport: app.sport, event_ids: ids, markets, target_decimal: targetDecimal, leg_count: legCount, exact_legs: exact, min_odds: +$('#find-min').value, max_odds: +$('#find-max').value, live_only: $('#find-live').checked, skip_blowouts: $('#parlay-blowout-shield').checked, max_spread: 10.5 }) });
    const p = d.parlay;
    if (!p?.legs?.length) { $('#props-output').innerHTML = '<div class="empty-card">No parlay matched the requested target.</div>'; return; }
    renderParlayResult(p, targetDecimal, exact);
  } catch (e) { $('#props-output').innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}

async function loadTop() {
  const el = $('#top-body'); el.innerHTML = '<div class="empty">Calculating ML, Spread &amp; Total plays…</div>';
  try {
    const d = await api('/api/top-plays', { method: 'POST', body: JSON.stringify({ sport: app.sport }) });
    el.innerHTML = d.plays?.length ? d.plays.map(p => `<article class="top-row"><div><div class="eyebrow">${esc(p.short_matchup)} · ${esc(p.market_type || 'Moneyline')}${p.ev_edge != null ? ` · EV ${p.ev_edge > 0 ? '+' : ''}${p.ev_edge}%` : ''}</div><h3>${esc(p.pick)}</h3><div class="muted">Projected ${esc(p.predicted)} · Spread ${esc(p.spread ?? 'N/A')} · Total ${esc(p.total ?? 'N/A')}${(p.reasons || []).length ? ` · ${esc(p.reasons.join(' | '))}` : ''}</div></div><div class="top-score"><b>${Number(p.win_conf).toFixed(1)}%</b><span>win confidence</span></div><button class="add-btn" data-top="${esc(p.event_id)}" data-pick="${esc(p.pick)}" data-match="${esc(p.short_matchup)}" data-am="${p.american || -110}" data-dec="${p.decimal || amDec(p.american || -110)}" data-prob="${p.win_conf}">+ Slip</button></article>`).join('') : '<div class="empty-card">No upcoming qualified plays.</div>';
    document.querySelectorAll('[data-top]').forEach(b => b.onclick = () => {
      app.slip.push({ pick: b.dataset.pick, sport: app.sport, matchup: b.dataset.match, am_odds: +b.dataset.am, dec_odds: +b.dataset.dec, hit_prob: +b.dataset.prob, source: 'Top Plays', projection_source: 'Coupled Context Brain + 25K Simulation', snapshot_age: 'Current' });
      renderSlip(); openSlipDrawer(); toast('Top play added');
    });
  } catch (e) { el.innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}
function setupMatchups() {
  const el = $('#matchup-controls'); if (!app.games.length) { el.innerHTML = '<div class="empty-card">No matchups available.</div>'; return; }
  el.innerHTML = `<select id="matchup-select" class="field">${app.games.map((g, i) => `<option value="${i}">${esc(g.away_name)} @ ${esc(g.home_name)}</option>`).join('')}</select><button class="primary" id="run-matchup">Run 25K simulation</button>`;
  $('#run-matchup').onclick = runMatchup;
}
async function runMatchup() {
  const g = app.games[+$('#matchup-select').value]; $('#matchup-body').innerHTML = '<div class="empty">Running 25,000 simulations…</div>';
  try {
    const d = await api('/api/simulate', { method: 'POST', body: JSON.stringify({ sport: app.sport, event_id: g.event_id, sims: 25000 }) });
    const s = d.simulation;
    const notes = (s.context_notes || []).map(n => `<span>${esc(n)}</span>`).join(' · ');
    $('#matchup-body').innerHTML = `<div class="battle-card"><div><div class="eyebrow">${esc(g.away_name)}</div><h2>${s.away_win_prob}%</h2><span>Projected ${s.proj_away_score}</span></div><div class="battle-center"><span>Spread ${esc(g.spread ?? 'N/A')}</span><b>O/U ${esc(g.over_under ?? 'N/A')}</b><span>Fair spread ${Number(s.fair_spread).toFixed(1)} · Fair total ${Number(s.fair_total).toFixed(1)}</span><div class="muted">${notes}</div></div><div><div class="eyebrow">${esc(g.home_name)}</div><h2>${s.home_win_prob}%</h2><span>Projected ${s.proj_home_score}</span></div></div><div class="control-row"><button class="primary" id="add-away-ml">Add ${esc(g.away_abbr)} ML</button><button class="primary" id="add-home-ml">Add ${esc(g.home_abbr)} ML</button></div>`;
    $('#add-away-ml').onclick = () => addML(g, `${g.away_name} ML`, g.away_abbr, g.away_ml, s.away_win_prob);
    $('#add-home-ml').onclick = () => addML(g, `${g.home_name} ML`, g.home_abbr, g.home_ml, s.home_win_prob);
  } catch (e) { $('#matchup-body').innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}
function addML(g, pick, abbr, am, prob) {
  am = am || prob_toFallback(prob);
  app.slip.push({ pick, sport: app.sport, matchup: `${g.away_abbr} @ ${g.home_abbr}`, am_odds: +am, dec_odds: amDec(am), hit_prob: +prob, source: 'Matchup Lab', projection_source: 'Coupled Context Brain + 25K simulation', snapshot_age: 'Not applicable' });
  renderSlip(); openSlipDrawer(); toast('Moneyline added');
}
function prob_toFallback(p) { p = Number(p) / 100; return p >= .5 ? `-${Math.round(p / (1 - p) * 100)}` : `+${Math.round((1 - p) / p * 100)}`; }

async function loadScripts() {
  const el = $('#scripts-body'); el.innerHTML = '<div class="empty">Simulating game scripts…</div>';
  try {
    const d = await api('/api/scripts', { method: 'POST', body: JSON.stringify({ sport: app.sport }) });
    el.innerHTML = d.scripts?.length ? d.scripts.map(r => `<article class="script-card"><div><div class="eyebrow">${esc(r.game.start_time || 'Upcoming')}</div><h3>${esc(r.game.away_name)} @ ${esc(r.game.home_name)}</h3></div><span class="script-badge rank${r.script.rank}">${esc(r.script.label)}</span><div class="script-stats"><div><span>${esc(r.script.favorite)} blowout</span><b>${Number(r.script.favorite_blowout_pct).toFixed(1)}%</b></div><div><span>Close game</span><b>${Number(r.script.close_game_pct).toFixed(1)}%</b></div><div><span>Projected</span><b>${r.sim.proj_away_score}–${r.sim.proj_home_score}</b></div></div></article>`).join('') : '<div class="empty-card">No upcoming scripts available.</div>';
  } catch (e) { el.innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}
function setupExplorer() {
  const el = $('#explorer-controls'); if (!app.games.length) return;
  el.innerHTML = `<select id="explorer-select" class="field">${app.games.map((g, i) => `<option value="${i}">${esc(g.away_name)} @ ${esc(g.home_name)}</option>`).join('')}</select><button class="primary" id="run-explorer">Analyze players</button>`;
  $('#run-explorer').onclick = loadExplorer;
}
async function loadExplorer() {
  const el = $('#explorer-body'); if (!app.games.length) { el.innerHTML = '<div class="empty-card">No games available.</div>'; return; }
  const g = app.games[+($('#explorer-select')?.value || 0)];
  el.innerHTML = '<div class="empty">Loading player projections…</div>';
  try {
    const d = await api('/api/player-explorer', { method: 'POST', body: JSON.stringify({ sport: app.sport, event_id: g.event_id }) });
    const rows = d.players || [];
    el.innerHTML = rows.length ? `<div class="props-grid">${rows.slice(0, 60).map(p => `<article class="prop-card"><div class="player-name">${esc(p.Player || p.player || 'Player')}</div><div class="prop-market">${esc(p.Market || p.market || '')}</div><div class="prop-stats"><div><span>Projection</span><b>${esc(p.Projection || p.proj || '—')}</b></div><div><span>Line</span><b>${esc(p.Line || p.line || '—')}</b></div><div><span>Probability</span><b>${esc(p['Sim. Probability'] || p.hit_prob || '—')}%</b></div></div><div class="source">${esc(p['Projection Source'] || p.projection_source || 'Existing player model')}</div></article>`).join('')}</div>` : '<div class="empty-card">No player rows available for this matchup.</div>';
  } catch (e) { el.innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}
async function loadNfl() {
  const el = $('#nfl-body'); el.innerHTML = '<div class="empty">Loading NFL data and projections…</div>';
  try {
    const s = await api('/api/nfl/status'), games = await api('/api/games?sport=NFL');
    el.innerHTML = `<div class="nfl-summary"><div class="metric"><span>Seasons</span><strong>${esc((s.seasons || []).join(' · '))}</strong></div>${Object.entries(s.tables || {}).map(([k, v]) => `<div class="metric"><span>${esc(k)}</span><strong>${v}</strong></div>`).join('')}</div><div class="control-row"><select id="nfl-game" class="field">${(games.games || []).map((g, i) => `<option value="${i}">${esc(g.away_name)} @ ${esc(g.home_name)}</option>`).join('')}</select><button class="primary" id="nfl-sim">Run NFL matchup + player lab</button></div><div id="nfl-output"></div>`;
    $('#nfl-sim').onclick = async () => {
      const g = games.games[+$('#nfl-game').value]; $('#nfl-output').innerHTML = '<div class="empty">Loading NFL simulation…</div>';
      try {
        const d = await api('/api/game-script', { method: 'POST', body: JSON.stringify({ sport: 'NFL', event_id: g.event_id }) });
        const sim = d.simulation || {}, ins = d.insights || {};
        $('#nfl-output').innerHTML = `<article class="battle-card nfl-battle"><div><div class="eyebrow">${esc(g.away_name)}</div><h2>${esc(sim.away_mean ?? '—')}</h2><span>Projected points</span></div><div class="battle-center"><b>Spread ${esc(g.spread ?? 'N/A')}</b><span>Total ${esc(g.over_under ?? 'N/A')}</span><span>${esc(sim.weather || ins.weather || '')}</span></div><div><div class="eyebrow">${esc(g.home_name)}</div><h2>${esc(sim.home_mean ?? '—')}</h2><span>Projected points</span></div></article><div class="empty-card">${esc(JSON.stringify(ins))}</div>`;
      } catch (e) { $('#nfl-output').innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
    };
  } catch (e) { el.innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}
async function loadPerformance(showLoading = false) {
  if (performanceLoading) return;
  performanceLoading = true;
  const el = $('#performance-body');
  if (showLoading || !el.innerHTML) el.innerHTML = '<div class="empty">Refreshing live wager tracking…</div>';
  try {
    const live = await api('/api/live');
    const [d, p, diag] = await Promise.all([
      api('/api/tickets'),
      api('/api/paper-picks'),
      api('/api/model-diagnostics').catch(() => null),
    ]);
    renderModelDiagnostics(diag);
    const tickets = d.tickets || [], pending = tickets.filter(t => t.result === 'PENDING'), settled = tickets.filter(t => ['WON', 'LOST', 'PUSH', 'VOID'].includes(t.result));
    const liveByTicket = {}; (live.legs || []).forEach(x => (liveByTicket[x.ticket_id] || (liveByTicket[x.ticket_id] = [])).push(x));
    const won = settled.filter(t => t.result === 'WON').length, lost = settled.filter(t => t.result === 'LOST').length;
    const paid = settled.filter(t => t.actual_payout != null), wagered = paid.reduce((v, t) => v + Number(t.wager || 0), 0);
    const profit = paid.reduce((v, t) => v + Number(t.actual_payout) - Number(t.wager), 0);
    let html = `<div class="metrics perf-metrics"><div class="metric"><span>Settled record</span><strong>${won}W · ${lost}L</strong></div><div class="metric"><span>Wagered · payout entered</span><strong>$${wagered.toFixed(2)}</strong></div><div class="metric"><span>Net profit · confirmed payouts</span><strong>${profit >= 0 ? '+$' : ''}${profit.toFixed(2)}</strong></div></div>`;
    const autoSettled = live.settled || [];
    if (autoSettled.length) html += `<div class="empty-card" style="margin-bottom:14px;color:#80e2ae">${autoSettled.length} ticket(s) finished. Results saved automatically and removed from live tracking.</div>`;
    html += `<div class="notify-bar">
      <div><strong>🔔 Selective Windows Live Alerts</strong><div class="muted">Toggle <b>🔔 Notify</b> only on the specific legs you want Windows popups for — unmarked legs track silently. Checks live stats every 20s even when minimized.</div></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap">
        <button class="button accent-btn" id="enable-win-alerts" type="button">${typeof Notification !== 'undefined' && Notification.permission === 'granted' ? '✓ Windows Alerts Enabled' : '🔔 Enable Windows Alerts'}</button>
        <button class="button quiet" id="test-win-alert" type="button">Test Popup</button>
      </div>
    </div>`;
    html += '<div class="section-head"><div><div class="eyebrow">LIVE WAGER TRACKER</div><h2>Pending tickets</h2><p class="muted">Score and player stats refresh every 30 seconds while this page is open (watched legs poll every 20s globally).</p></div><span class="muted">Auto-refresh · Live</span></div>';
    if (!pending.length) html += '<div class="empty-card">No pending placed wagers to track.</div>';
    const watchedMap = getWatchedLegs();
    for (const t of pending) {
      const legs = liveByTicket[t.ticket_id] || [];
      html += `<article class="ticket"><div class="ticket-top"><div><b>${esc(t.bet_type)} · ${esc(t.sportsbook)} · ${legs.length || t.leg_count} legs</b><div class="muted">${esc(t.placed_at)} · $${Number(t.wager).toFixed(2)} · ${esc(t.total_american)}</div></div><span class="ticket-status">PENDING</span></div><div class="leg-list">`;
      for (const x of legs) {
        const s = x.state || {}, event = x.event || {}, label = s.status || (x.error ? 'Feed error' : 'Game not found');
        const legKey = `${t.ticket_id}::${x.leg.leg_number}`;
        const isWatched = Boolean(watchedMap[legKey]);
        const liveStat = s.current != null && s.line != null ? `<div class="muted">Live ${esc(s.market || 'stat')}: <b>${Number(s.current).toFixed(1)} / ${Number(s.line).toFixed(1)}</b></div><div class="prob" style="margin:8px 0"><i style="width:${Math.max(0, Math.min(100, Number(s.progress || 0) * 100))}%"></i></div>` : '';
        const note = x.error || x.nba_feed_warning || s.note || s.game_status || event.status || 'Waiting for game update';
        html += `<div class="leg-row" style="display:block"><div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap"><b>${esc(x.leg.pick)}</b><div style="display:flex;align-items:center;gap:8px"><button class="notify-toggle ${isWatched ? 'active' : ''}" type="button" data-watch-leg="${esc(legKey)}" data-watch-label="${esc(x.leg.pick)}">${isWatched ? '🔔 Notify ON' : '🔕 Notify Off'}</button><b>${esc(label)}</b></div></div><div class="muted">${esc(x.leg.matchup)} · ${esc(s.score || 'Score unavailable')}${event.period ? ` · Period ${esc(event.period)}` : ''}${event.clock ? ` · ${esc(event.clock)}` : ''}</div>${liveStat}<div class="muted">${esc(note)}</div></div>`;
      }
      html += `</div><div class="settle-row" style="grid-template-columns:repeat(auto-fit,minmax(150px,1fr))"><label>Ticket result<select class="field settle-result"><option>WON</option><option>LOST</option><option>PUSH</option><option>VOID</option></select></label><label>Actual sportsbook payout<input class="field settle-payout" type="number" min="0" step=".01" placeholder="Including returned stake"></label><button class="primary settle-ticket" data-ticket="${esc(t.ticket_id)}">Manual settlement</button></div><div class="settle-legs">`;
      for (const leg of (t.legs || [])) html += `<label class="muted" style="display:block;margin-top:8px">Leg ${leg.leg_number}: ${esc(leg.pick)}<select class="field settle-leg-result" data-leg="${leg.leg_number}"><option>PENDING</option><option>WON</option><option>LOST</option><option>PUSH</option><option>VOID</option></select></label>`;
      html += '</div></article>';
    }
    html += '<div class="section-head"><div><div class="eyebrow">SAVED RESULTS</div><h2>Settled ticket history</h2></div></div>';
    html += settled.length ? settled.map(t => `<article class="ticket"><div class="ticket-top"><div><b>${esc(t.bet_type)} · ${esc(t.sportsbook)}</b><div class="muted">${esc(t.placed_at)} · $${Number(t.wager).toFixed(2)} · ${esc(t.total_american)}</div></div><span class="ticket-status">${esc(t.result)}</span></div><div class="leg-list">${(t.legs || []).map(l => `<div class="leg-row"><span>${esc(l.pick)} <span class="muted">· ${esc(l.matchup)}</span></span><b>${esc(l.result)}</b></div>`).join('')}</div><div class="muted">${t.actual_payout != null ? `Sportsbook payout: $${Number(t.actual_payout).toFixed(2)} · Profit: $${(Number(t.actual_payout) - Number(t.wager)).toFixed(2)}` : 'Result auto-saved; sportsbook payout not entered.'}</div></article>`).join('') : '<div class="empty-card">No settled tickets yet. Final results will be saved here automatically.</div>';
    html += p.picks?.length ? `<div class="section-head"><div><div class="eyebrow">PAPER SIGNAL LOG</div><h2>Generated recommendations</h2></div></div><div class="table-wrap"><table><thead><tr>${Object.keys(p.picks[0]).map(k => `<th>${esc(k)}</th>`).join('')}</tr></thead><tbody>${p.picks.slice(0, 100).map(r => `<tr>${Object.keys(r).map(k => `<td>${esc(r[k])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>` : '';
    el.innerHTML = html;
    const enBtn = $('#enable-win-alerts');
    if (enBtn) enBtn.onclick = async () => {
      const ok = await requestWindowsNotificationPermission();
      enBtn.textContent = ok ? '✓ Windows Alerts Enabled' : 'Blocked in Browser Settings';
    };
    const testBtn = $('#test-win-alert');
    if (testBtn) testBtn.onclick = async () => {
      const ok = await requestWindowsNotificationPermission();
      if (ok) {
        sendWindowsNotification('Apex Quant Live Alert Test', '🏀 Example: Wembanyama +2 PTS → 22 / 24.5 Points (2.5 left)');
        toast('Windows test notification sent!');
      } else {
        toast('Allow notifications in your browser address bar to see Windows popups');
      }
    };
    document.querySelectorAll('[data-watch-leg]').forEach(btn => btn.onclick = async () => {
      const key = btn.dataset.watchLeg, lbl = btn.dataset.watchLabel;
      const nowOn = await toggleWatchedLeg(key, lbl);
      btn.classList.toggle('active', nowOn);
      btn.textContent = nowOn ? '🔔 Notify ON' : '🔕 Notify Off';
    });
    for (const b of document.querySelectorAll('.settle-ticket')) b.onclick = async () => {
      const card = b.closest('.ticket'), result = card.querySelector('.settle-result').value, payoutText = card.querySelector('.settle-payout').value;
      const legResults = [...card.querySelectorAll('.settle-leg-result')].map(x => x.value);
      if (!legResults.length || legResults.some(x => x === 'PENDING')) { toast('Choose a final result for every leg'); return; }
      try { await api('/api/settle', { method: 'POST', body: JSON.stringify({ ticket_id: b.dataset.ticket, result, actual_payout: payoutText === '' ? null : +payoutText, leg_results: legResults }) }); toast('Ticket settlement saved'); loadPerformance(true); } catch (e) { toast(e.message); }
    };
  } catch (e) { el.innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
  finally { performanceLoading = false; }
}
async function loadBankrollConfig() {
  try {
    const cfg = await api('/api/bankroll');
    app.bankroll = cfg;
    if ($('#bk-amount')) $('#bk-amount').value = cfg.bankroll;
    if ($('#bk-profile')) $('#bk-profile').value = cfg.risk_profile;
    if ($('#bk-unit')) $('#bk-unit').value = cfg.unit_size;
    const pill = $('#bankroll-summary-pill');
    if (pill) pill.textContent = `Bankroll: $${Number(cfg.bankroll).toFixed(0)} · ${cfg.profile_meta?.label || cfg.risk_profile}`;
  } catch (_) {}
}

async function saveBankrollConfig() {
  const btn = $('#bk-save');
  if (btn) btn.disabled = true;
  try {
    const cfg = await api('/api/bankroll', {
      method: 'POST',
      body: JSON.stringify({
        bankroll: Number($('#bk-amount').value || 1000),
        risk_profile: $('#bk-profile').value,
        unit_size: Number($('#bk-unit').value || 20),
      }),
    });
    app.bankroll = cfg;
    const pill = $('#bankroll-summary-pill');
    if (pill) pill.textContent = `Bankroll: $${Number(cfg.bankroll).toFixed(0)} · ${cfg.profile_meta?.label || cfg.risk_profile}`;
    toast('Bankroll & Kelly guardrails saved');
  } catch (e) { toast(e.message); }
  finally { if (btn) btn.disabled = false; }
}

function renderSgpStacks(stacks) {
  const wrap = $('#sgp-stacks-wrap'), out = $('#sgp-stacks-output');
  if (!wrap || !out) return;
  if (!stacks.length) { wrap.classList.add('hidden'); out.innerHTML = ''; return; }
  wrap.classList.remove('hidden');
  out.innerHTML = stacks.map((s, idx) => {
    const am = Number(s.fair_sgp_american_odds) > 0 ? `+${s.fair_sgp_american_odds}` : String(s.fair_sgp_american_odds);
    const legsHtml = (s.legs || []).map((l, li) => `<li style="display:flex;justify-content:space-between;align-items:center;gap:8px"><span><b>${esc(l.pick)}</b> <span class="muted">(${Number(l.american_odds) > 0 ? '+' : ''}${l.american_odds} · ${l.hit_prob_pct}%)</span></span><button class="chart-mini-btn" data-sgp-leg-chart="${idx}:${li}" type="button">📊</button></li>`).join('');
    const insights = (s.pairwise_insights || []).map(x => `<span class="gate-pill">${esc(x.label)} (${x.rho > 0 ? '+' : ''}${x.rho})</span>`).join('');
    return `<article class="result-card sgp-stack-card">
      <div class="lock-head"><span class="eyebrow">${esc(s.matchup)} · ${s.leg_count}-LEG SGP STACK</span><span class="sgp-lift-badge">+${s.correlation_lift_pct}% Synergy Lift</span></div>
      <h3>${esc(s.synergy_verdict)}</h3>
      <div class="lock-kpi-strip">
        <div class="lock-kpi"><span>Correlated Hit</span><b class="pos">${s.correlated_hit_prob_pct}%</b></div>
        <div class="lock-kpi"><span>Naive Hit</span><b>${s.naive_hit_prob_pct}%</b></div>
        <div class="lock-kpi"><span>Fair SGP Odds</span><b>${esc(am)} (${s.fair_sgp_decimal_odds}x)</b></div>
      </div>
      <ul class="reason-list">${legsHtml}</ul>
      <div class="gate-pills">${insights}</div>
      <div class="candidate-actions"><span></span><button class="add-btn" data-sgp-stack="${idx}" type="button">+ Add SGP Stack to Slip</button></div>
    </article>`;
  }).join('');
  document.querySelectorAll('[data-sgp-leg-chart]').forEach(btn => btn.onclick = () => {
    const [si, li] = btn.dataset.sgpLegChart.split(':').map(Number);
    const s = stacks[si], l = (s.legs || [])[li];
    if (!l) return;
    openPropDetail({ Sport: s.sport, EventId: s.event_id, Player: l.target, Market: l.market, Matchup: s.matchup, Source: 'FanDuel', 'Alt Line Pick': `${l.side} ${l.line} ${l.market}`, 'Hit Prob %': l.hit_prob_pct, 'EV Edge %': 0 });
  });
  document.querySelectorAll('[data-sgp-stack]').forEach(btn => btn.onclick = () => {
    const s = stacks[+btn.dataset.sgpStack];
    (s.legs || []).forEach(l => {
      if (!app.slip.some(x => x.pick === l.pick && x.matchup === s.matchup)) {
        app.slip.push({ pick: l.pick, sport: s.sport, matchup: s.matchup, event_id: s.event_id, target: l.target, market: l.market, side: l.side, line: l.line, am_odds: l.american_odds, dec_odds: amDec(l.american_odds), hit_prob: l.hit_prob_pct, source: 'Correlated SGP Stack', projection_source: 'Apex v3.0 Copula SGP', snapshot_age: 'Current' });
      }
    });
    renderSlip(); openSlipDrawer(); toast('Correlated SGP stack added to slip');
  });
}

async function simulateSlipSgp() {
  const box = $('#slip-sgp-result');
  if (!box) return;
  if (app.slip.length < 2) { toast('Add at least 2 legs to simulate a correlated SGP'); return; }
  box.classList.remove('hidden');
  box.innerHTML = '<div class="empty">Running 25,000-trial Gaussian Copula joint simulation…</div>';
  try {
    const legs = app.slip.map(x => ({
      pick: x.pick, sport: x.sport || app.sport, matchup: x.matchup, event_id: x.event_id || x.matchup,
      target: x.target || String(x.pick).split('—')[0].trim(),
      market: x.market || String(x.pick), side: String(x.pick).toLowerCase().includes('under') ? 'Under' : 'Over',
      hit_prob_pct: Number(x.hit_prob || 55),
    }));
    const d = await api('/api/sgp-simulate', { method: 'POST', body: JSON.stringify({ legs, sims: 25000 }) });
    const am = Number(d.fair_sgp_american_odds) > 0 ? `+${d.fair_sgp_american_odds}` : String(d.fair_sgp_american_odds);
    const liftCls = Number(d.correlation_lift_pct) < 0 ? 'neg' : '';
    const ins = (d.pairwise_insights || []).map(x => `<span class="gate-pill ${x.rho < 0 ? 'warn' : ''}">${esc(x.label)}: ${x.rho > 0 ? '+' : ''}${x.rho}</span>`).join('') || '<span class="muted">All legs are across independent games.</span>';
    box.innerHTML = `<article class="result-card sgp-stack-card">
      <div class="lock-head"><span class="eyebrow">25K JOINT COPULA SGP SIMULATION (${d.legs} LEGS)</span><span class="sgp-lift-badge ${liftCls}">${d.correlation_lift_pct >= 0 ? '+' : ''}${d.correlation_lift_pct}% Correlation Lift</span></div>
      <h3>${esc(d.synergy_verdict)}</h3>
      <div class="lock-kpi-strip">
        <div class="lock-kpi"><span>True Correlated Hit</span><b class="pos">${d.correlated_hit_prob_pct}%</b></div>
        <div class="lock-kpi"><span>Independent (Naive)</span><b>${d.naive_hit_prob_pct}%</b></div>
        <div class="lock-kpi"><span>Fair SGP Odds</span><b>${esc(am)} (${d.fair_sgp_decimal_odds}x)</b></div>
        <div class="lock-kpi"><span>Kelly Stake</span><b>$${Number(d.sizing?.recommended_stake || 0).toFixed(2)}</b></div>
      </div>
      <div class="gate-pills">${ins}</div>
    </article>`;
  } catch (e) { box.innerHTML = `<div class="empty-card">${esc(e.message)}</div>`; }
}

async function runPretipCheck() {
  const btn = $('#global-pretip-check'), banner = $('#pretip-banner');
  if (btn) { btn.disabled = true; btn.textContent = 'Checking…'; }
  try {
    const d = await api('/api/pretip-check', { method: 'POST', body: JSON.stringify({ sport: app.sport, slip: app.slip }) });
    const warns = d.slip_warnings || [], alerts = d.game_alerts || [];
    banner.classList.remove('hidden');
    banner.classList.toggle('has-critical', warns.some(w => w.severity === 'CRITICAL'));
    const warnHtml = warns.length ? `<div style="margin-top:8px">${warns.map(w => `<div style="color:#fca5a5"><b>[${esc(w.severity)}]</b> ${esc(w.pick)} — ${esc(w.reason)}</div>`).join('')}</div>` : '';
    const alertHtml = alerts.length ? `<div class="muted" style="margin-top:6px">${alerts.map(a => {
      const parts = [];
      if (a.out_count) parts.push(`${a.out_count} OUT (${esc((a.out_players || []).slice(0, 3).join(', '))})`);
      if (a.questionable_count) parts.push(`${a.questionable_count} GTD`);
      const goalies = Object.entries(a.nhl_goalies || {}).map(([t, g]) => `${t} G: ${g.name} (${g.confirmed ? 'Confirmed' : 'Proj'})`);
      if (goalies.length) parts.push(goalies.join(' · '));
      const starters = Object.entries(a.confirmed_starters || {}).map(([t, list]) => `${t} Starters: ${list.slice(0, 5).join(', ')}`);
      if (starters.length && d.sport !== 'NHL') parts.push(starters.join(' | '));
      if ((a.lineup_notes || []).length) parts.push(`⚠️ ${a.lineup_notes.join('; ')}`);
      return `<div><b>${esc(a.matchup)}</b>: ${parts.join(' · ') || 'Lineup checked'}</div>`;
    }).join('')}</div>` : '<div class="muted" style="margin-top:6px">No new injury/lineup flags across the current slate.</div>';
    banner.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;gap:12px"><strong>🩺 Pre-Tip Check (${esc(d.sport)}) — ${d.games_scanned} games scanned · ${d.games_with_alerts} with injury updates (model cache refreshed)</strong><button class="button quiet" type="button" onclick="this.closest('#pretip-banner').classList.add('hidden')">Dismiss</button></div>${warnHtml}${alertHtml}`;
    toast(warns.length ? `${warns.length} Bet Slip injury warning(s)!` : 'Pre-tip lineup check complete');
  } catch (e) { toast(e.message); }
  finally { if (btn) { btn.disabled = false; btn.textContent = '🩺 Pre-Tip Check'; } }
}

function renderModelDiagnostics(diag) {
  const el = $('#model-diagnostics-body');
  if (!el) return;
  if (!diag) { el.innerHTML = ''; return; }
  const ml = diag.prop_ml || {}, markets = Object.values(ml.markets || {}), cal = diag.live_calibration || {}, ar = diag.auto_retrain || {};
  const arBadge = `<div class="stake-pill" style="margin-bottom:12px">🔄 Auto-Retrain Brain: ${esc(ar.status || 'Active')} · ${esc(ar.mode || '7-day automatic daemon')}${ar.next_retrain_due ? ` · Next auto-refresh: ${esc(String(ar.next_retrain_due).slice(0, 10))}` : ''}</div>`;
  const mlTable = markets.length ? `<div class="table-wrap"><table><thead><tr><th>League</th><th>Stat</th><th>OOS Samples</th><th>XGBoost MAE</th><th>L10 Baseline MAE</th><th>MAE Gain</th><th>Raw → Calibrated Brier</th></tr></thead><tbody>${markets.map(m => `<tr><td>${esc(m.sport)}</td><td><b>${esc(m.stat)}</b></td><td>${m.oos_samples}</td><td><b>${m.ml_mae}</b></td><td>${m.baseline_l10_mae}</td><td class="${m.mae_improvement_pct >= 0 ? 'edge-positive' : 'edge-negative'}">${m.mae_improvement_pct >= 0 ? '+' : ''}${m.mae_improvement_pct}%</td><td>${m.raw_brier} → <b>${m.calibrated_brier}</b></td></tr>`).join('')}</tbody></table></div>` : '<div class="muted">Walk-forward ML prop models are training or not yet generated.</div>';
  const buckets = (cal.buckets || []).filter(b => b.count > 0);
  const calHtml = buckets.length ? `<div class="table-wrap" style="margin-top:12px"><table><thead><tr><th>Predicted Bucket</th><th>Settled Legs</th><th>Avg Predicted</th><th>Actual Hit %</th><th>Calibration Gap</th></tr></thead><tbody>${buckets.map(b => `<tr><td><b>${esc(b.bucket)}</b></td><td>${b.count}</td><td>${b.predicted_pct}%</td><td><b>${b.actual_pct}%</b></td><td class="${Math.abs(b.gap_pct) <= 5 ? 'edge-positive' : ''}">${b.gap_pct >= 0 ? '+' : ''}${b.gap_pct}%</td></tr>`).join('')}</tbody></table></div>` : '<div class="muted" style="margin-top:10px">No settled legs yet — calibration buckets populate automatically as tickets settle.</div>';
  el.innerHTML = `<div class="diag-card"><div class="eyebrow">APEX QUANT 4.0 · WALK-FORWARD OUT-OF-SAMPLE ML BACKTEST &amp; AUTO-RETRAIN</div><h3>XGBoost Prop &amp; Minutes Hybrid Diagnostics</h3>${arBadge}${mlTable}<div class="eyebrow" style="margin-top:16px">LIVE SETTLED LEG CALIBRATION ${cal.brier_score != null ? `· BRIER ${cal.brier_score}` : ''}</div>${calHtml}</div>`;
}

function renderWpMarkets() {
  const list = $('#wp-market-list');
  if (!list) return;
  const sports = [...document.querySelectorAll('.wp-sport:checked')].map(x => x.value);
  const bySport = {
    NBA: ['Points', 'Rebounds', 'Assists', '3-Pointers Made', 'PR', 'PA', 'PRA', 'RA'],
    CBB: ['Points', 'Rebounds', 'Assists', '3-Pointers Made', 'PR', 'PA', 'PRA', 'RA'],
    NHL: ['Shots on Goal', 'Points', 'Goals'],
    NFL: ['Passing Yards', 'Rushing Yards', 'Receiving Yards', 'Receptions', 'Pass + Rush Yards', 'Rush Attempts', 'Pass Completions', 'Pass Attempts'],
  };
  const prevState = {};
  document.querySelectorAll('.wp-market').forEach(x => { prevState[x.value] = x.checked; });
  const markets = [];
  for (const sp of sports) {
    for (const m of (bySport[sp] || [])) {
      if (!markets.includes(m)) markets.push(m);
    }
  }
  list.innerHTML = markets.length
    ? markets.map(m => {
        const checked = m in prevState ? prevState[m] : true;
        return `<label class="prop-market-check"><input type="checkbox" class="wp-market" value="${esc(m)}" ${checked ? 'checked' : ''}> ${esc(m)}</label>`;
      }).join('')
    : '<div class="muted">Select at least one sport above to choose propositions.</div>';
}

async function loadWeeklyPlanner() {
  const out = $('#wp-output'), sumEl = $('#wp-summary');
  if (!out) return;
  const sports = [...document.querySelectorAll('.wp-sport:checked')].map(x => x.value);
  if (!sports.length) { toast('Select at least one sport'); return; }
  out.innerHTML = '<div class="empty">Fetching live 7-day ESPN schedule across selected leagues…</div>';
  if (sumEl) sumEl.innerHTML = '';
  try {
    const d = await api('/api/weekly-planner', {
      method: 'POST',
      body: JSON.stringify({
        sports,
        days: 7,
        start_stake: Number($('#wp-stake').value || 2),
        target_decimal: Number($('#wp-target').value || 10),
        picks_per_game: Number($('#wp-ppg').value || 3),
        min_leg_odds: Number($('#wp-min-odds').value || -900),
        max_leg_odds: Number($('#wp-max-odds').value || -350),
        mode: $('#wp-mode').value,
        reinvest_pct: Number($('#wp-reinvest').value || 50),
      }),
    });
    app.weeklyLoaded = true;
    app.weeklyData = d;
    renderWeeklyPlanner(d);
  } catch (e) {
    out.innerHTML = `<div class="empty-card">${esc(e.message)}</div>`;
  }
}

function renderWeeklyPlanner(d) {
  const s = d.summary || {}, days = d.days || [];
  const sumEl = $('#wp-summary'), out = $('#wp-output');
  const amTarget = Number(s.target_american) > 0 ? `+${s.target_american}` : String(s.target_american || '');
  if (sumEl) {
    sumEl.innerHTML = `<div class="metrics">
      <div class="metric"><span>7-Day Total Games</span><strong>${s.total_games_week ?? 0}</strong></div>
      <div class="metric"><span>Days Able to Hit ${s.target_decimal}x</span><strong class="good">${s.qualifying_days ?? 0} / ${days.length}</strong></div>
      <div class="metric"><span>Legs Needed for ${s.target_decimal}x (${esc(amTarget)})</span><strong>${s.legs_needed_for_target} legs</strong></div>
      <div class="metric"><span>7-Day Potential (If Target Hits)</span><strong class="good">$${Number(s.projected_end_bankroll || 0).toFixed(2)}</strong></div>
    </div>
    <p class="muted" style="margin-top:8px">${esc(s.note || '')} · Odds Range: <b>${s.min_leg_odds} to ${s.max_leg_odds}</b> (avg ${s.avg_leg_odds} / ${s.avg_leg_dec}x · est. ${s.est_single_leg_hit_pct}% per leg). Click <b>⚡ Build This Day's Parlay</b> on any day card to run the 7-Gate Context Brain and generate actual picks.</p>`;
  }
  out.innerHTML = days.map((day, idx) => {
    const sportBadges = Object.entries(day.games_by_sport || {}).map(([sp, cnt]) => `<span class="wp-sport-pill">${esc(sp)}: ${cnt}</span>`).join('') || '<span class="muted">No games scheduled</span>';
    const matchPreview = (day.sample_matchups || []).slice(0, 5).join(' · ');
    const statusBadge = day.can_hit_target
      ? `<span class="lock-tier tier1">✓ ${day.planned_dec}x Target Achievable</span>`
      : `<span class="lock-tier tier3">Light Day (Max ${day.max_achievable_dec}x)</span>`;
    const amStr = day.planned_am > 0 ? `+${day.planned_am}` : String(day.planned_am || '—');
    return `<article class="result-card wp-day-card ${day.can_hit_target ? 'wp-qualifies' : 'wp-light'}" data-wp-idx="${idx}">
      <div class="lock-head"><strong>${esc(day.day_label)}</strong>${statusBadge}</div>
      <div class="eyebrow">${esc(day.slate_grade)} · ${day.total_games} Games · Up to ${day.max_quality_picks} quality picks</div>
      <div class="wp-sport-badges">${sportBadges}</div>
      <div class="lock-kpi-strip">
        <div class="lock-kpi"><span>Parlay Odds</span><b>${day.planned_dec}x (${esc(amStr)})</b></div>
        <div class="lock-kpi"><span>Legs Used</span><b>${day.planned_legs} legs</b></div>
        <div class="lock-kpi"><span>Est. Hit Prob</span><b>${day.est_hit_prob_pct}%</b></div>
        <div class="lock-kpi"><span>Potential Payout</span><b class="pos wp-payout">$${Number(day.potential_payout || 0).toFixed(2)}</b></div>
      </div>
      ${day.banked_profit > 0 ? `<div class="stake-pill">Locked Safe Profit (if hit): +$${Number(day.banked_profit).toFixed(2)}</div>` : ''}
      <div class="wp-custom-row">
        <span class="muted">Custom stake ($):</span>
        <input type="number" class="field wp-day-stake" data-wp-stake="${idx}" value="${Number(day.day_stake || 0).toFixed(2)}" min="0" step="1">
        <span class="muted wp-custom-profit">Profit: <b>+$${Number(day.potential_profit || 0).toFixed(2)}</b></span>
      </div>
      ${matchPreview ? `<div class="muted" style="font-size:11px">${esc(matchPreview)}${day.total_games > 5 ? ` +${day.total_games - 5} more` : ''}</div>` : ''}
      ${day.total_games > 0 ? `<div class="candidate-actions"><span></span><button class="button accent-btn wp-build-btn" data-wp-build="${idx}" type="button">⚡ Build This Day's Parlay</button></div>` : ''}
    </article>`;
  }).join('');

  document.querySelectorAll('.wp-day-stake').forEach(inp => inp.oninput = () => {
    const i = +inp.dataset.wpStake, day = days[i];
    const st = Math.max(0, Number(inp.value || 0));
    const dec = Number(day.planned_dec || 0);
    const pay = dec > 1 ? st * dec : 0;
    const prof = Math.max(0, pay - st);
    const card = inp.closest('.wp-day-card');
    const payEl = card.querySelector('.wp-payout'), profEl = card.querySelector('.wp-custom-profit');
    if (payEl) payEl.textContent = `$${pay.toFixed(2)}`;
    if (profEl) profEl.innerHTML = `Profit: <b>+$${prof.toFixed(2)}</b>`;
  });

  document.querySelectorAll('.wp-build-btn').forEach(btn => btn.onclick = async () => {
    const i = +btn.dataset.wpBuild, day = days[i];
    const card = btn.closest('.wp-day-card');
    const customStake = Number(card.querySelector('.wp-day-stake')?.value || day.day_stake || 2) || 2;
    const sports = [...document.querySelectorAll('.wp-sport:checked')].map(x => x.value);
    const box = $('#wp-built-parlay');
    box.classList.remove('hidden');
    box.innerHTML = `<div class="empty">Running 7-Gate Context Brain + XGBoost Hybrid + SGP Copula for ${esc(day.day_label)} (${day.total_games} games)…</div>`;
    box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    btn.disabled = true; btn.textContent = 'Building…';
    try {
      const res = await api('/api/weekly-planner/build-parlay', {
        method: 'POST',
        body: JSON.stringify({
          date: day.date,
          sports,
          markets: [...document.querySelectorAll('.wp-market:checked')].map(x => x.value),
          include_game_picks: Boolean($('#wp-inc-games')?.checked),
          min_leg_odds: Number($('#wp-min-odds').value || -900),
          max_leg_odds: Number($('#wp-max-odds').value || -350),
          target_decimal: Number($('#wp-target').value || 10),
          picks_per_game: Number($('#wp-ppg').value || 3),
          stake: customStake,
          live_only: Boolean($('#wp-live-only')?.checked),
        }),
      });
      renderBuiltDayParlay(res, day.day_label);
    } catch (e) {
      box.innerHTML = `<div class="empty-card">${esc(e.message)}</div>`;
    } finally {
      btn.disabled = false; btn.textContent = "⚡ Build This Day's Parlay";
    }
  });
}

function renderBuiltDayParlay(res, dayLabel) {
  const box = $('#wp-built-parlay');
  const legs = res.legs || [];
  if (!legs.length) {
    box.innerHTML = `<div class="empty-card">${esc(res.message || 'No qualified parlay legs found for this date.')}</div>`;
    return;
  }
  const amStr = Number(res.total_american) > 0 ? `+${res.total_american}` : String(res.total_american);
  const legsHtml = legs.map((l, idx) => {
    const legAm = Number(l.american_odds) > 0 ? `+${l.american_odds}` : String(l.american_odds);
    const isPreview = String(l.source || '') === 'Model Est.';
    const srcBadge = isPreview
      ? '<span class="src-badge preview">Model Preview</span>'
      : '<span class="src-badge live">FanDuel Live</span>';
    const chartBtn = l.category === 'Player Prop' ? `<button class="chart-mini-btn" data-wp-leg-chart="${idx}" type="button">📊 Chart</button>` : '<span></span>';
    return `<li class="pro-leg-row">
      <div class="pro-leg-main">
        <strong>${idx + 1}. ${esc(l.pick)}</strong>
        <div class="pro-leg-meta"><span>${esc(l.sport)} · ${esc(l.matchup)}</span>${srcBadge}</div>
      </div>
      <span class="leg-odds-pill">${esc(legAm)} · ${Number(l.decimal_odds).toFixed(2)}x</span>
      <span class="leg-hit-pill">${l.hit_prob_pct}%</span>
      ${chartBtn}
    </li>`;
  }).join('');
  box.innerHTML = `<article class="result-card sgp-stack-card">
    <div class="lock-head">
      <span class="eyebrow">BUILT PARLAY PLAN · ${esc(dayLabel)} · ${res.leg_count} LEGS</span>
      <span class="sgp-lift-badge">${res.live_legs_count} Live · ${res.preview_legs_count} Model Preview</span>
    </div>
    <h3>${res.total_decimal}x (${esc(amStr)}) · $${Number(res.stake).toFixed(2)} → $${Number(res.potential_payout).toFixed(2)} (+$${Number(res.potential_profit).toFixed(2)})</h3>
    <div class="lock-kpi-strip">
      <div class="lock-kpi"><span>Correlated Hit Prob</span><b class="pos">${res.correlated_hit_prob_pct}%</b></div>
      <div class="lock-kpi"><span>Independent Hit</span><b>${res.naive_hit_prob_pct}%</b></div>
      <div class="lock-kpi"><span>Correlation Lift</span><b>${res.correlation_lift_pct >= 0 ? '+' : ''}${res.correlation_lift_pct}%</b></div>
      <div class="lock-kpi"><span>Synergy</span><b>${esc(res.synergy_verdict)}</b></div>
    </div>
    <ul class="pro-leg-list">${legsHtml}</ul>
    <div class="candidate-actions">
      <button class="button quiet" type="button" onclick="this.closest('#wp-built-parlay').classList.add('hidden')">Close</button>
      <button class="primary" id="wp-add-all-slip" type="button">+ Add All ${legs.length} Legs to Bet Slip</button>
    </div>
  </article>`;
  box.querySelectorAll('[data-wp-leg-chart]').forEach(btn => btn.onclick = () => {
    const l = legs[+btn.dataset.wpLegChart];
    if (!l) return;
    openPropDetail({ Sport: l.sport, Date: res.date, EventId: l.event_id, Player: l.target, Market: l.market, Matchup: l.matchup, Source: l.source, 'Alt Line Pick': `${l.side} ${l.line} ${l.market}`, 'Hit Prob %': l.hit_prob_pct, 'EV Edge %': l.ev_edge_pct ?? 0 });
  });
  $('#wp-add-all-slip').onclick = () => {
    legs.forEach(l => {
      if (!app.slip.some(x => x.pick === l.pick && x.matchup === l.matchup)) {
        app.slip.push({
          pick: l.pick, sport: l.sport, matchup: l.matchup, event_id: l.event_id,
          target: l.target, market: l.market, side: l.side, line: l.line,
          am_odds: l.american_odds, dec_odds: l.decimal_odds, hit_prob: l.hit_prob_pct,
          source: l.source || 'Weekly Planner', projection_source: '7-Gate Weekly Planner Parlay', snapshot_age: 'Current',
        });
      }
    });
    renderSlip(); openSlipDrawer(); toast(`Added ${legs.length}-leg parlay to Bet Slip`);
  };
}

const WATCH_STORAGE_KEY = 'apex_watch_legs_v1';
const _lastWatchedStats = {};
let _globalWatchTimer = null;

function getWatchedLegs() {
  try { return JSON.parse(localStorage.getItem(WATCH_STORAGE_KEY) || '{}') || {}; }
  catch (_) { return {}; }
}
function saveWatchedLegs(map) {
  try { localStorage.setItem(WATCH_STORAGE_KEY, JSON.stringify(map)); } catch (_) {}
  updateWatchPill();
}
function updateWatchPill() {
  const pill = $('#global-watch-pill');
  if (!pill) return;
  const count = Object.keys(getWatchedLegs()).length;
  pill.classList.toggle('hidden', count === 0);
  pill.textContent = `🔔 ${count} Watched`;
}
async function requestWindowsNotificationPermission() {
  if (typeof Notification === 'undefined') return false;
  if (Notification.permission === 'granted') return true;
  if (Notification.permission === 'denied') return false;
  try { return (await Notification.requestPermission()) === 'granted'; }
  catch (_) { return false; }
}
function playAlertChime() {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator(), gain = ctx.createGain();
    osc.type = 'sine'; osc.frequency.setValueAtTime(880, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(1320, ctx.currentTime + 0.14);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.25);
    osc.connect(gain); gain.connect(ctx.destination);
    osc.start(); osc.stop(ctx.currentTime + 0.26);
  } catch (_) {}
}
function sendWindowsNotification(title, body) {
  playAlertChime();
  if (typeof Notification !== 'undefined' && Notification.permission === 'granted') {
    try { new Notification(title, { body, silent: false }); } catch (_) {}
  }
  toast(`${title}: ${body}`);
}
async function toggleWatchedLeg(legKey, label) {
  const map = getWatchedLegs();
  if (map[legKey]) {
    delete map[legKey];
    delete _lastWatchedStats[legKey];
    saveWatchedLegs(map);
    toast(`Alerts muted for ${label}`);
    return false;
  }
  await requestWindowsNotificationPermission();
  map[legKey] = { label, addedAt: Date.now() };
  saveWatchedLegs(map);
  toast(`🔔 Windows alerts ON for ${label}`);
  startGlobalWatchPoller();
  return true;
}
async function pollWatchedLegsBackground() {
  const watched = getWatchedLegs();
  const keys = Object.keys(watched);
  if (!keys.length) return;
  try {
    const live = await api('/api/live');
    const activeKeys = new Set();
    for (const x of (live.legs || [])) {
      const key = `${x.ticket_id}::${x.leg.leg_number}`;
      activeKeys.add(key);
      if (!watched[key]) continue;
      const s = x.state || {};
      const cur = s.current != null ? Number(s.current) : null;
      const line = s.line != null ? Number(s.line) : null;
      const status = String(s.status || '');
      const prev = _lastWatchedStats[key];
      if (!prev) {
        _lastWatchedStats[key] = { current: cur, status };
        continue;
      }
      const isCashedNow = /cashed|hit|won/i.test(status) && !/cashed|hit|won/i.test(prev.status || '');
      if (isCashedNow) {
        sendWindowsNotification('✅ PICK CASHED!', `${x.leg.pick} (${cur != null ? cur.toFixed(1) : status})`);
      } else if (cur != null && prev.current != null && cur > prev.current) {
        const delta = +(cur - prev.current).toFixed(1);
        const rem = line != null ? Math.max(0, +(line - cur).toFixed(1)) : null;
        const remTxt = rem === 0 ? 'LINE HIT! ✅' : (rem != null ? `${rem} left` : '');
        sendWindowsNotification(`🔔 +${delta} ${s.market || 'STAT'} UPDATE`, `${x.leg.pick} → ${cur.toFixed(1)}${line != null ? ` / ${line.toFixed(1)}` : ''} ${remTxt}`);
      }
      _lastWatchedStats[key] = { current: cur, status };
    }
    // Clean up settled legs that are no longer pending
    let pruned = false;
    for (const k of keys) {
      if (!activeKeys.has(k)) { delete watched[k]; delete _lastWatchedStats[k]; pruned = true; }
    }
    if (pruned) saveWatchedLegs(watched);
  } catch (_) {}
}
function startGlobalWatchPoller() {
  updateWatchPill();
  if (_globalWatchTimer) return;
  _globalWatchTimer = setInterval(pollWatchedLegsBackground, 20000);
}

init();
startGlobalWatchPoller();
