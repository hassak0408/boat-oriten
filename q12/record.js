// 1=2お得レース通知（オッズを使わない）：毎日の記録（名前は2026-10-23に付け直し：お得度＝線との比、来る確率＝的中見込み、安定型＝B、配当型＝A、的中型＝C、勝負レース＝強い通知）
// q12/models.json に並べた目ごとに、まだ記録していない日（START〜前の日）について、BoatraceOpenAPI v1 の1日ファイルを読み、
// 展示の出た全レースの見込みと印（★★・★）、その目の結果を q12/<csv>_年.csv に足し、q12/summary.md を作り直す。
// models.json に hit（確率モデル）がある目は「的中見込み」（その目が来る確率＝来る確率。列の名前は前のまま）の列も足す。
// 最後の列は「確定オッズ」（その目の確定オッズ。turnmark のデータが出た日から埋める。出ていない日は次の回にもう一度読む）。
//   node q12/record.js            … 前の日まで
//   Q12_LOCAL_DIR=フォルダ node q12/record.js  … ネットに出ずに、フォルダの YYYYMMDD.json を読む（確かめ用）
//   Q12_TM_DIR=フォルダ … 確定オッズも、フォルダの YYYYMMDD.json（turnmark と同じ形）から読む（確かめ用）
const fs = require('fs');
const path = require('path');
const Q12 = require('./q12core.js');
const C4 = require('./course4.js');   // 4号艇のきまり（版12）
const DIR = __dirname;
const CFG = JSON.parse(fs.readFileSync(path.join(DIR, 'models.json'), 'utf8'));
const UA = 'boat-oriten (+https://github.com/hassak0408/boat-oriten)';
const VN = {1:'桐生',2:'戸田',3:'江戸川',4:'平和島',5:'多摩川',6:'浜名湖',7:'蒲郡',8:'常滑',9:'津',10:'三国',11:'びわこ',12:'住之江',13:'尼崎',14:'鳴門',15:'丸亀',16:'児島',17:'宮島',18:'徳山',19:'下関',20:'若松',21:'芦屋',22:'福岡',23:'唐津',24:'大村'};
const HEAD = ['日付','場','場名','R','締切','印','見込み','線比5','線比2','p0','p1','p2','結果','戻り'];
const ODDS_COL = '確定オッズ';
const TM_URL = 'https://raw.githubusercontent.com/turnmark/api/gh-pages/docs/v1/';
const ODDS_DAYS = 60;   // 確定オッズの空きを埋めにいく日数（さかのぼり）

function jstToday() { return process.env.Q12_TODAY || new Date(Date.now() + 9 * 3600e3).toISOString().slice(0, 10); }   // Q12_TODAY は確かめ用
function addDays(d, n) { const t = new Date(d + 'T00:00:00Z'); t.setUTCDate(t.getUTCDate() + n); return t.toISOString().slice(0, 10); }
const dayCache = {};
async function loadDay(d) {
  if (dayCache[d] !== undefined) return dayCache[d];
  const ymd = d.replace(/-/g, '');
  let J = null;
  if (process.env.Q12_LOCAL_DIR) {
    const f = path.join(process.env.Q12_LOCAL_DIR, ymd + '.json');
    J = fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, 'utf8')) : null;
  } else {
    const url = `https://boatraceopenapi.github.io/api/v1/${ymd.slice(0, 4)}/${ymd}.json`;
    for (let i = 0; i < 3 && J === null; i++) {
      try {
        const r = await fetch(url, { headers: { 'User-Agent': UA } });
        if (r.status === 404) break;
        if (r.ok) J = await r.json();
      } catch (e) { /* もう一度 */ }
      if (J === null) await new Promise(s => setTimeout(s, 3000));
    }
  }
  dayCache[d] = J;
  return J;
}
const tmCache = {};
async function loadTM(d) {           // その日の確定オッズ（turnmark）。まだ出ていなければ null
  if (tmCache[d] !== undefined) return tmCache[d];
  const ymd = d.replace(/-/g, '');
  let J = null;
  if (process.env.Q12_TM_DIR) {
    const f = path.join(process.env.Q12_TM_DIR, ymd + '.json');
    J = fs.existsSync(f) ? JSON.parse(fs.readFileSync(f, 'utf8')) : null;
  } else {
    for (let i = 0; i < 2 && J === null; i++) {
      try {
        const r = await fetch(`${TM_URL}${ymd.slice(0, 4)}/${ymd}.json`, { headers: { 'User-Agent': UA } });
        if (r.status === 404) break;
        if (r.ok) J = await r.json();
      } catch (e) { /* もう一度 */ }
      if (J === null) await new Promise(s => setTimeout(s, 2000));
    }
  }
  tmCache[d] = J;
  return J;
}
function finalOdds(TM, v, rno, c) {   // その目の確定オッズ（数）。レースが無い・オッズが無いときは 'なし'
  const race = ((((TM.programs || {}).stadiums || {})[String(v)] || {}).races || {})[String(rno)];
  const o = race && race.odds ? race.odds[c.payout] : null;
  if (!o) return 'なし';
  let a = c.boats[0], b = c.boats[1];
  if (c.payout === 'quinella' && a > b) { const t = a; a = b; b = t; }
  const x = (o[String(a)] || {})[String(b)];
  return (typeof x === 'number' && x > 0) ? String(x) : 'なし';
}
// ファイルの列をいまの形にそろえる（確定オッズの列が無ければ空で足す）
function migrate(f, head) {
  if (!fs.existsSync(f)) return;
  const L = fs.readFileSync(f, 'utf8').split('\n').filter(s => s.trim());
  if (L[0] === head.join(',')) return;
  if (L[0] + ',' + ODDS_COL === head.join(',')) {
    fs.writeFileSync(f, [L[0] + ',' + ODDS_COL].concat(L.slice(1).map(s => s + ',')).join('\n') + '\n');
    console.log(f, 'に確定オッズの列を足した');
  }
}
// 確定オッズの空きを埋める（turnmark が出た日だけ）
async function fillOdds(c, end) {
  const re = new RegExp('^' + c.csv + '_\\d{4}\\.csv$');
  const from = addDays(end, -ODDS_DAYS);
  for (const fn of fs.readdirSync(DIR).filter(x => re.test(x)).sort()) {
    const f = path.join(DIR, fn);
    const L = fs.readFileSync(f, 'utf8').split('\n').filter(s => s.trim());
    const hd = L[0].split(','), di = hd.indexOf('日付'), vi = hd.indexOf('場'), ri = hd.indexOf('R'), oi = hd.indexOf(ODDS_COL);
    if (oi < 0) continue;
    let filled = 0;
    for (let i = 1; i < L.length; i++) {
      const a = L[i].split(',');
      if (a[oi] !== undefined && a[oi] !== '') continue;
      if (a[di] < from || a[di] > end) continue;
      const TM = await loadTM(a[di]);
      if (!TM) continue;
      while (a.length < hd.length) a.push('');
      a[oi] = finalOdds(TM, a[vi], a[ri], c); L[i] = a.join(','); filled++;
    }
    if (filled) { fs.writeFileSync(f, L.join('\n') + '\n'); console.log(c.label, fn, '確定オッズを埋めた行', filled); }
  }
}
// 目の結果：中止は null、目の艇の返還は1.0、的中は払戻÷100
function outcome(race, c) {
  const res = race.result || {};
  const pays = (res.payouts || {})[c.payout] || [];
  const rf = res.refunds || [];
  if (c.boats.some(b => rf.indexOf(b) >= 0)) return ['返還', 1];
  if (!pays.length) return null;
  let amt = 0; pays.forEach(p => { if (p.combination === c.combo) amt += Number(p.amount) || 0; });
  return amt > 0 ? ['的中', amt / 100] : ['外れ', 0];
}
function readAll(prefix) {                // 列はファイルの1行目に合わせて読む（的中見込みの列の有り無しどちらでも）
  const rows = [];
  const re = new RegExp('^' + prefix + '_\\d{4}\\.csv$');
  fs.readdirSync(DIR).filter(f => re.test(f)).sort().forEach(f => {
    const L = fs.readFileSync(path.join(DIR, f), 'utf8').split('\n').filter(s => s.trim());
    const hd = L[0].split(',');
    L.slice(1).forEach(s => { const a = s.split(','); const o = {}; hd.forEach((h, i) => o[h] = a[i]); rows.push(o); });
  });
  return rows;
}
function section(c, M, rows, PM) {
  const out = [`## ${c.label}`, '', `モデル：${M.name}（${M.made}）。★★＝お得度（払戻の見込み÷お得なレースの上位2%の線、3本の平均）が1.00以上、★＝上位5%の線で1以上（★★を除く）。1点100円として数える。${c.note ? c.note : ''}` +
    (PM ? `来る確率のモデル：${PM.name}（${PM.made}）。` : ''), ''];
  const sel = rows.filter(r => r['結果'] !== '中止' && r['結果'] !== '');
  function line(name, R) {
    const n = R.length, hit = R.filter(r => r['結果'] === '的中').length, ret = R.reduce((a, r) => a + Number(r['戻り']), 0);
    return `| ${name} | ${n} | ${hit} | ${n ? (ret / n * 100).toFixed(1) + '%' : '-'} | ${(ret - n).toFixed(1)} |`;
  }
  const bts = r => { const hm = (r['締切'] || '').slice(0, 5); return hm >= '10:00' && hm <= '20:50'; };
  const star = r => r['印'] === '★★' || r['印'] === '★';
  out.push('| 形 | 点 | 的中 | 回収 | 損益（単位） |', '| --- | --- | --- | --- | --- |');
  out.push(line('★★', sel.filter(r => r['印'] === '★★')));
  out.push(line('★以上（★★と★）', sel.filter(star)));
  out.push(line('★以上・締切10:00〜20:50', sel.filter(r => star(r) && bts(r))));
  const pm = c.pmin || 0.25, pok = r => r['的中見込み'] !== undefined && r['的中見込み'] !== '' && Number(r['的中見込み']) >= pm;
  const em = c.evmin || 0.8, odd = r => Number(r[ODDS_COL]) > 0, ev = r => Number(r['的中見込み']) * Number(r[ODDS_COL]);
  if (c.hit) {
    out.push(line(`★★・来る確率${Math.round(pm * 100)}%以上`, sel.filter(r => r['印'] === '★★' && pok(r))));
    out.push(line(`★以上・来る確率${Math.round(pm * 100)}%以上`, sel.filter(r => star(r) && pok(r))));
    out.push(line(`★以上・来る確率${Math.round(pm * 100)}%未満`, sel.filter(r => star(r) && !pok(r))));
    const b2 = sel.filter(r => r['印'] === '★★' && pok(r));
    out.push(line(`★★・来る確率${Math.round(pm * 100)}%以上・確定オッズで期待値${em}以上（参考：確定オッズでの見送り。通知では使わない）`, b2.filter(r => odd(r) && ev(r) >= em)));
    out.push(line(`★★・来る確率${Math.round(pm * 100)}%以上・確定オッズで期待値${em}未満（参考：その見送った分）`, b2.filter(r => odd(r) && ev(r) < em)));
    out.push(line(`★★・確定オッズで期待値${em}以上`, sel.filter(r => r['印'] === '★★' && odd(r) && ev(r) >= em)));
    const wait = b2.filter(r => !odd(r) && r[ODDS_COL] !== 'なし').length;
    if (wait) out.push(`| （確定オッズ待ち：★★・来る確率${Math.round(pm * 100)}%以上 ${wait}点） | | | | |`);
  }
  out.push(line(`参考：全部のレースで${c.combo}（欠場がらみを除く）`, sel.filter(r => r['印'] !== '欠場')));
  out.push('', '月ごと（★以上）', '', '| 月 | 点 | 的中 | 回収 | 損益 |', '| --- | --- | --- | --- | --- |');
  const months = [...new Set(sel.map(r => r['日付'].slice(0, 7)))].sort();
  months.forEach(m => out.push(line(m, sel.filter(r => r['日付'].startsWith(m) && star(r)))));
  out.push('', '月ごと（★★）', '', '| 月 | 点 | 的中 | 回収 | 損益 |', '| --- | --- | --- | --- | --- |');
  months.forEach(m => out.push(line(m, sel.filter(r => r['日付'].startsWith(m) && r['印'] === '★★'))));
  if (c.hit) {
    out.push('', `月ごと（★★・来る確率${Math.round(pm * 100)}%以上）`, '', '| 月 | 点 | 的中 | 回収 | 損益 |', '| --- | --- | --- | --- | --- |');
    months.forEach(m => out.push(line(m, sel.filter(r => r['日付'].startsWith(m) && r['印'] === '★★' && pok(r)))));
  }
  out.push('');
  return out;
}
const WXF = process.env.Q12_WX_FROM || '';           // 版18：通知が「気象がそのレースの値に変わるのを待つ」（WX_WAIT）ようになった日。この日から、展示は公式の直前情報・気象は v1 の確定の値で数える（通知の見る値と、約9割で同じ）
function wxFin(d, r, pv) {
  const q = r.preview || {}; if (!(WXF && d >= WXF) || q.wind_speed === null || q.wind_speed === undefined) return pv;
  const o = Object.assign({}, pv); ['wind_speed', 'wind_direction_number', 'wave_height', 'weather_number', 'air_temperature', 'water_temperature'].forEach(k => { o[k] = q[k]; }); return o;
}
function newBets(L) {                                 // 版18：隠れた率の機械の券（★★・締切10:00〜20:50・1点ずつ）の成績。Q12_BETS27（例 '2-1,4-5'）に書いた券は「買う」、ほかは「見るだけ」
  if (!L.length) return [];
  const B = (process.env.Q12_BETS27 || '').split(',').map(x => x.trim()), T = { n: 0, h: 0, r: 0 }, f = x => (x >= 0 ? '+' : '−') + Math.abs(Math.round(x)).toLocaleString() + '円';
  const rows = L.map(({ c, rows }) => {
    const X = rows.filter(r => r['印'] === '★★' && r['締切'] >= '10:00' && r['締切'] <= '20:50' && r['結果'] !== '中止'), n = X.length, h = X.filter(r => r['結果'] === '的中').length, t = X.reduce((a, r) => a + Number(r['戻り']), 0), buy = B.includes(c.combo);
    if (buy) { T.n += n; T.h += h; T.r += t; }
    return `| 2連単 ${c.combo} | ${buy ? '買う' : '見るだけ'} | ${n} | ${h}（${n ? (h / n * 100).toFixed(1) : '-'}%） | ${n ? (t / n * 100).toFixed(1) : '-'}% | ${f((t - n) * 100)} |`;
  });
  return ['', `## 出走表に無い率の機械の券（版18、${process.env.Q12_Y2027_FROM}から、1点100円）`, '', '| 券 | 通知 | レース | 的中 | 回収 | 損益 |', '|---|---|---|---|---|---|', ...rows,
    ...(T.n ? [`| 買う券の合計 | | ${T.n} | ${T.h} | ${(T.r / T.n * 100).toFixed(1)}% | ${f((T.r - T.n) * 100)} |`] : []), ''];
}
function ngPart() {                                    // 版18：朝のメールの「1-2を見送るレース」の一覧が効いているか（hid.js が足す ng_年.csv。締切10:00〜20:50・1か2号艇の返還を除く・2連単1-2 を1点100円で買った場合）
  const F = fs.readdirSync(DIR).filter(f => /^ng_\d{4}\.csv$/.test(f)).sort(); if (!F.length) return [];
  const X = F.flatMap(f => fs.readFileSync(path.join(DIR, f), 'utf8').trim().split('\n').slice(1).map(l => l.split(','))).filter(a => a[3] >= '10:00' && a[3] <= '20:50' && a[7] !== '返還'); if (!X.length) return [];
  const g = (nm, L) => { const n = L.length, h = L.filter(a => Number(a[7]) > 0).length, t = L.reduce((s, a) => s + Number(a[7]), 0), q = L.reduce((s, a) => s + Number(a[8]), 0); return `| ${nm} | ${n} | ${h}（${n ? (h / n * 100).toFixed(1) : '-'}%） | ${n ? (t / n * 100).toFixed(1) : '-'}% | ${n ? (q / n * 100).toFixed(1) : '-'}% |`; };
  const d = X.map(a => a[0]).sort(), f8 = x => `${x.slice(0, 4)}-${x.slice(4, 6)}-${x.slice(6, 8)}`;
  return ['', `## 1-2を見送るレースの一覧（版18の朝のメール、${f8(d[0])}〜${f8(d[d.length - 1])}）`, '', '調べたとき（2017〜2026年）：一覧 的中11.5%・回収71.3%、あと1つ 15.4%・79.0%、しるし無し 21.8%・84.6%。', '', '| 朝のしるし | レース | 1-2が来た | 2連単1-2の回収 | 2連複1=2の回収 |', '|---|---|---|---|---|',
    g('一覧（2つ以上か優勝戦）', X.filter(a => a[6] === '1')), g('あと1つ', X.filter(a => a[6] !== '1' && a[4] === '1')), g('しるし無し', X.filter(a => a[4] === '0')), ''];
}
function topU(R, end, CADO, PV, KYU, CAND, GAI) {   // summary.md のいちばん上：いまの買い方（全部＝安定型B＋配当型A＋的中型C）の通算・月ごと・直近7日のレース。R＝{A,B,C}：各モデルの行。CADO＝4号艇のきまりの判定、PV＝公式の preview での印、KYU＝1・2号艇の級（どれも 日付|場|R → 行）
  // 版12を貼った日（はっさくさんに聞いて入れる）。この日から ①4号艇がカド得意の分を買った分から外す ②印を、通知と同じ公式の preview（展示を見つけたとき）で出したものに替える（その記録が無いレースは v1 の確定した preview のまま）
  const CADO_FROM = process.env.Q12_CADO_FROM || '';
  // 版13を貼った日（はっさくさんに聞いて入れる）。この日から級のきまり（①1・2号艇ともB級は勝負でなくても2点（7〜9月は1点）②1号艇B級・2号艇A級は勝負レースだけ買う）で数える
  const KYU_FROM = process.env.Q12_KYU_FROM || '';
  // 版14を貼った日（はっさくさんに聞いて入れる）。この日から勝負レースは3点（7〜9月は1点）で数え、級のきまりは使わない（版13の級のきまりは KYU_FROM〜この日の前の日まで）
  const STRONG3_FROM = process.env.Q12_STRONG3_FROM || '';
  const KYU_TO = process.env.Q12_KYU_TO || '';
  // 「勝負レースだけ」（通知の ONLY_STRONG＝true）にした日。この日から、勝負でないレースは買った分に入れない
  const ONLY_FROM = process.env.Q12_ONLY_STRONG_FROM || '';
  const win = r => { const hm = (r['締切'] || '').slice(0, 5); return hm >= '10:00' && hm <= '20:50'; };
  const ok = r => r['結果'] !== '中止' && r['結果'] !== '' && win(r);
  const pick = { B: r => r['印'] === '★★' && Number(r['的中見込み']) >= 0.25, A: r => r['印'] === '★★', C: r => r['印'] === '★★' };
  const TAG = { B: '安定', A: '配当', C: '的中' };
  const U = new Map();
  ['B', 'A', 'C'].forEach(k => (R[k] || []).forEach(r => {
    if (!ok(r) || !pick[k](r)) return;
    const key = r['日付'] + '|' + r['場'] + '|' + r['R'];
    const u = U.get(key) || Object.assign({}, r, { 選ばれ方: '', 強さ: 0 });
    u['選ばれ方'] += (u['選ばれ方'] ? '・' : '') + TAG[k]; u['強さ'] = Math.max(u['強さ'], Number(r['線比2']) || 0); U.set(key, u);   // 強さ＝お得度（選ばれた形の線との比の一番高いもの）
  }));
  // 公式の preview の印があるレースは、その印で選び直した形（Upv、版12の通知と同じ判断）。CADO_FROM（版12を貼った日）から、買った分はこちらで数える
  const Upv = new Map(U);
  if (PV) {
    for (const key of [...Upv.keys()]) if (PV.has(key)) Upv.delete(key);
    for (const [key, p] of PV) {
      if (!ok(p)) continue;
      const tags = [], st = [];
      if (p['安定'] === '★★' && Number(p['来る確率']) >= 0.25) { tags.push('安定'); st.push(Number(p['安定比'])); }
      if (p['配当'] === '★★') { tags.push('配当'); st.push(Number(p['配当比'])); }
      if (p['的中'] === '★★') { tags.push('的中'); st.push(Number(p['的中比'])); }
      if (tags.length) Upv.set(key, { '日付': p['日付'], '場': p['場'], '場名': p['場名'], 'R': p['R'], '締切': p['締切'], '結果': p['結果'], '戻り': p['戻り'], '的中見込み': p['来る確率'], '選ばれ方': tags.join('・'), '強さ': Math.max(...st), '公式': 1 });
    }
  }
  const Ufin = new Map(U);   // 確定の preview で選んだ形（確かめと同じ）
  if (CADO_FROM && PV) { for (const key of [...U.keys()]) if (U.get(key)['日付'] >= CADO_FROM) U.delete(key); for (const [key, u] of Upv) if (u['日付'] >= CADO_FROM) U.set(key, u); }
  // 4号艇のきまり（版12）：4号艇がカド得意なら買わない。CADO_FROM（版12を貼った日）から、その分を「買った分」から外す。それまでは参考に数えるだけ
  const isCado = r => { const c = (CADO || new Map()).get(r['日付'] + '|' + r['場'] + '|' + r['R']); return !!(c && c['得意'] === '1'); };
  const STRONG = 1.1, SWEET = [0.25, 0.32], STRONG_UNITS = 2, SUMMER_ONE = true;   // 勝負レース（お得度1.10以上・または来る確率25〜32%）は2点（版14を貼った日 STRONG3_FROM から3点）・7〜9月は1点（通知の STRONG・SWEET・STRONG_UNITS・SUMMER_ONE と同じ）
  const suOf = r => (STRONG3_FROM && r['日付'] >= STRONG3_FROM) ? 3 : STRONG_UNITS;   // その日の通知の勝負レースの点数
  const SU_TXT = STRONG3_FROM ? `${STRONG_UNITS}点（${STRONG3_FROM}から3点・値段の見張りで2点か1点に下げる日あり）` : `${STRONG_UNITS}点`;
  const pOf = r => Number(r['的中見込み']);
  // 版16（乱数9本、Q12_SEED9_FROM の日から）：9本はお得度のばらつきが小さいので、勝負の線①を STRONG9 にした（2019〜22年で勝負レースの数が3本の機械と同じになる線、seed_units2.py）
  const SEED9_FROM = process.env.Q12_SEED9_FROM || '', STRONG9 = 1.075;
  const Y27S = process.env.Q12_Y2027_FROM || '', STRONG27 = Number(process.env.Q12_STRONG27 || 1.075);   // 版18：2027年の日の勝負の線①（1/2 に決め直したら q12.yml で変える）
  const strongLine = r => (Y27S && r['日付'] >= Y27S) ? STRONG27 : (SEED9_FROM && r['日付'] >= SEED9_FROM) ? STRONG9 : STRONG;
  // 版18の候補（1/2 にはっさくさんが選んだもの、q12.yml の Q12_RULES27＝'4,12,19' のように書く。空なら使わない）。2027年の日（Q12_Y2027_FROM）からだけ。通知の RULE4・RULE12・RULE19 と同じ
  //   4＝4〜6コースに、1コースの艇より平均STが0.02以上速い艇がいる★★は勝負レース／12＝1・2号艇ともB級は勝負でなくても3点（7〜9月は1点）／19＝1号艇B1の★★は勝負レース
  const RULES27 = (process.env.Q12_RULES27 || '').split(',').map(x => x.trim()).filter(x => x);
  const rOn = (r, k) => !!Y27S && r['日付'] >= Y27S && RULES27.includes(k);
  const isG4 = r => { const g = (GAI || new Map()).get(r['日付'] + '|' + r['場'] + '|' + r['R']); return !!(g && g['差'] !== '' && Number(g['差']) >= 2); };
  const isB1 = r => cOf(r, 1) === 3;
  const strong0 = r => r['強さ'] >= strongLine(r) || (pOf(r) >= SWEET[0] && pOf(r) < SWEET[1]);   // 版17までの勝負レース（お得度・来る確率だけ）
  const strong = r => strong0(r) || (rOn(r, '4') && isG4(r)) || (rOn(r, '19') && isB1(r));
  const SUMMER3 = (process.env.Q12_SUMMER27 || '') === '3';   // 版18：7〜9月も3点にしたら '3'（通知の SUMMER_ONE＝false とそろえる。summer27.py）。2027年の日（Q12_Y2027_FROM）からだけ
  const summer = r => SUMMER_ONE && !(SUMMER3 && Y27S && r['日付'] >= Y27S) && ['07', '08', '09'].includes(String(r['日付']).slice(5, 7));   // 7〜9月は勝負レースも1点（5年とも7〜9月の勝負レースは100%未満。前の年までで決める確かめで損益が増えた、2026-10-23 夜）
  // 級のきまり（版13）：1・2号艇の級（1＝A1・2＝A2・3＝B1・4＝B2）。kbOf＝2艇ともB級で勝負でない（2点目を足す形）、kaOf＝1号艇B級・2号艇A級で勝負でない（買わない形）
  const kyuOf = r => (KYU || new Map()).get(r['日付'] + '|' + r['場'] + '|' + r['R']);
  const cOf = (r, i) => { const k = kyuOf(r); return k ? Number(k[i + '号艇']) : NaN; };
  const isBB = r => cOf(r, 1) >= 3 && cOf(r, 1) <= 4 && cOf(r, 2) >= 3 && cOf(r, 2) <= 4;
  const isBA = r => cOf(r, 1) >= 3 && cOf(r, 1) <= 4 && cOf(r, 2) >= 1 && cOf(r, 2) <= 2;
  const kbOf = r => isBB(r) && !strong(r) && !summer(r), kaOf = r => isBA(r) && !strong(r);
  const kyuOn = r => !!KYU_FROM && r['日付'] >= KYU_FROM && !(KYU_TO && r['日付'] >= KYU_TO);
  const S0 = [...U.values()].sort((a, b) => (a['日付'] + a['締切']).localeCompare(b['日付'] + b['締切']));
  const S1 = S0.filter(r => !(CADO_FROM && r['日付'] >= CADO_FROM && isCado(r)));
  const SG = S1.filter(r => !(kyuOn(r) && kaOf(r)));   // 通知が送る形（値段の見張りはこの全部で見る）
  const S = SG.filter(r => !(ONLY_FROM && r['日付'] >= ONLY_FROM && !strong(r)));   // 買った分（勝負レースだけにした日からは勝負でないレースを外す）
  const SC = S0.filter(isCado);   // 4号艇がカド得意の分（10月1日から。版12で買わない分）
  const SK1 = S1.filter(kbOf), SK2 = S1.filter(kaOf);   // 級のきまりの分（10月1日から）：版13で2点目を足す分・買わない分
  const sum = X => ({ n: X.length, hit: X.filter(r => r['結果'] === '的中').length, ret: X.reduce((a, r) => a + Number(r['戻り']), 0) });
  const yen = x => (x >= 0 ? '+' : '−') + Math.round(Math.abs(x) * 100).toLocaleString('ja-JP') + '円';
  const roi = t => t.n ? (t.ret / t.n * 100).toFixed(1) + '%' : '-';
  const FROM = '2026-10-23';   // 全部（安定＋配当＋的中）にした日（その前は安定型だけで買っていた）
  // 値段の見張り（版14）：通知のレースの「来る確率×確定オッズ」の平均＝値段から見た見込みの回収（結果を使わないので、実際の回収よりずっとぶれが小さい）。
  //   毎朝、前の日までの60日で出し（100レースに足りなければ120日まで広げる）、104%以上→勝負3点・100〜104%→2点まで・100%未満→1点。
  //   2022年3月〜2026年9月の60日の値は 真ん中112.0%・下5% 107.0%・一番低くて104.7%（ideas の tsukkomi7.py）。今日の分を q12/units.json に書き、通知（PRICE_GUARD）が読む
  const GUARD = [[1.04, 3], [1.00, 2], [-1, 1]];
  const GS = S0.filter(r => !isCado(r));   // 見張りで見るレース＝確かめ（tsukkomi7.py）と同じ：通知の形（全部）から4号艇カド得意を外したもの（級のきまり・勝負だけは入れない）
  const oddsOf = new Map();
  ['B', 'A', 'C'].forEach(k => (R[k] || []).forEach(r => { const o = Number(r['確定オッズ']); if (o > 0) oddsOf.set(r['日付'] + '|' + r['場'] + '|' + r['R'], o); }));
  const pxo = r => { const o = oddsOf.get(r['日付'] + '|' + r['場'] + '|' + r['R']), p = Number(r['的中見込み']); return (o > 0 && p > 0 && r['結果'] !== '返還') ? p * o : NaN; };
  const gMemo = new Map();
  const guardAt = day => {   // day の朝に使う上限（day の前の日まで）
    if (gMemo.has(day)) return gMemo.get(day);
    let g = null;
    for (const w of [60, 120]) {
      const from = addDays(day, -w), to = addDays(day, -1);
      const X = GS.filter(r => r['日付'] >= from && r['日付'] <= to), v = X.map(pxo).filter(Number.isFinite), vs = X.filter(strong).map(pxo).filter(Number.isFinite);
      if (v.length >= 100) { const x = v.reduce((a, b) => a + b, 0) / v.length; g = { x, n: v.length, xs: vs.length ? vs.reduce((a, b) => a + b, 0) / vs.length : NaN, ns: vs.length, from, to, w, cap: GUARD.find(q => x >= q[0])[1] }; break; }
    }
    gMemo.set(day, g); return g;
  };
  const capOf = r => { if (!(STRONG3_FROM && r['日付'] >= STRONG3_FROM)) return 99; const g = guardAt(r['日付']); return g ? g.cap : 99; };   // 版14を貼った日からだけ（その前の通知は見張りなし）
  // 版18：とくにお得な★★（お得度が線以上）を5点にしたら q12.yml の Q12_TOP27＝'1.13:5'（通知の TOP・TOP_UNITS とそろえる。strong5.py）。2027年の日からだけ・7〜9月は使わない・値段の見張りが3点のときだけ
  const TOP27 = (process.env.Q12_TOP27 || '').split(':').map(Number), isTop = r => TOP27.length === 2 && TOP27[1] > 3 && !!Y27S && r['日付'] >= Y27S && r['強さ'] >= TOP27[0] && !['07', '08', '09'].includes(String(r['日付']).slice(5, 7));
  const J79 = SUMMER3 && Y27S ? `7〜9月は1点（${Y27S}からは3点）` : '7〜9月は1点', TOPT = TOP27.length === 2 && TOP27[1] > 3 && Y27S ? `・お得度${TOP27[0].toFixed(2)}以上は${TOP27[1]}点（${Y27S}から、7〜9月は使わない）` : '';   // 文に出す点数の決まり
  const units = r => isTop(r) && capOf(r) >= 3 ? TOP27[1] : ((strong(r) && !summer(r)) || (kyuOn(r) && kbOf(r)) || (rOn(r, '12') && kbOf(r))) ? Math.min(suOf(r), capOf(r)) : 1;   // 版13（KYU_FROM〜KYU_TO の前の日）は、2艇ともB級も勝負でなくても2点。版14（STRONG3_FROM）から勝負レースは3点
  const sumU = X => ({ n: X.reduce((a, r) => a + units(r), 0), ret: X.reduce((a, r) => a + units(r) * Number(r['戻り']), 0) });
  const t = sum(S.filter(r => r['日付'] >= FROM)), t0 = sum(S.filter(r => r['日付'] < FROM)), tb = sum(S.filter(r => r['選ばれ方'].includes('安定')));
  const tu = sumU(S.filter(r => r['日付'] >= FROM)), ts = sum(S.filter(r => strong(r))), tsu = sumU(S);
  // 撤退ライン（stop_line.json、版14を貼ってからは stop_line_v14.json＝勝負3点の線）：買い始め（FROM）からの通算の損益が、効いているなら2,000点までに一度でも割る見込みが約6%（撤退）・約11%（注意）の線（版14の線は約4%・約12%）
  // 版18を貼った日（Y27S）からは、その日から損益を数え直し、④と⑫を3点にした形の線（stop_line_v18.json、stop_line27.py）と比べる。機械も点数の決まりも変わるので、前の版のもうけや負けを混ぜない（数え始めは前より早く止まる側）
  let lineTxt = '';
  try {
    const SV18 = !!Y27S && end >= Y27S && fs.existsSync(path.join(DIR, 'stop_line_v18.json')), SFROM = SV18 ? Y27S : FROM, tuAll = tu;
    const J = JSON.parse(fs.readFileSync(path.join(DIR, SV18 ? 'stop_line_v18.json' : STRONG3_FROM ? 'stop_line_v14.json' : 'stop_line.json'), 'utf8'));
    const at = (arr, n) => { const g = J.grid; if (n <= g[0]) return arr[0]; if (n >= g[g.length - 1]) return arr[arr.length - 1];
      const i = g.findIndex(x => x >= n); const f = (n - g[i - 1]) / (g[i] - g[i - 1]); return arr[i - 1] + f * (arr[i] - arr[i - 1]); };
    const tL = SV18 ? sumU(S.filter(r => r['日付'] >= SFROM)) : tu;
    const pl = (tL.ret - tL.n) * 100, st = at(J.stop, tL.n), wa = at(J.warn, tL.n);
    const state = !tL.n ? 'まだ買っていない' : pl < st ? '撤退ラインを割った → 買うのを止めて、モデルを確かめ直す' : pl < wa ? '注意ラインを割った → 勝負レースの点数を減らす（STRONG_UNITS＝' + (STRONG3_FROM ? '2 か 1' : '1') + '）か、安定型だけ（RULE＝安定）にして様子を見る' : 'ふつうのぶれの中';
    const keys = [100, 200, 500, 1000].map(n => `${n}点で${yen(at(J.stop, n) / 100)}`).join('・');
    lineTxt = (tL.n ? `撤退ライン：${SFROM}から ${tL.n}点で ${yen(st / 100)}（注意ライン ${yen(wa / 100)}）。いまの損益 ${yen(pl / 100)} → ${state}。${SV18 ? `（版18からの分だけで数える。${FROM}からの通算は ${tuAll.n}点・${yen(tuAll.ret - tuAll.n)}）` : ''}` : `撤退ライン：${SFROM}からの通算の損益で見る（${keys}。まだ買っていない）。`) +
      (J.p_stop ? `（効いていても、2,000点までに一度でも撤退ラインを割る見込みは約${J.p_stop}%・注意ラインは約${J.p_warn}%。${J.dd || ''}）` : '（効いていても、2,000点までに一度でも撤退ラインを割る見込みは約6%・注意ラインは約11%。75点で−2,000円ほどの負けは確かめの5年でも年に3〜4回あった）');
  } catch (e) { lineTxt = ''; }
  const today = addDays(end, 1), gt = guardAt(today);
  try {
    fs.writeFileSync(path.join(DIR, 'units.json'), JSON.stringify({ for: today, cap: gt ? gt.cap : null, x: gt ? Math.round(gt.x * 10000) / 10000 : null, n: gt ? gt.n : 0,
      x_strong: gt && gt.ns ? Math.round(gt.xs * 10000) / 10000 : null, n_strong: gt ? gt.ns : 0, from: gt ? gt.from : null, to: addDays(today, -1),
      rule: '前の日までの60日の通知の「来る確率×確定オッズ」の平均：104%以上→勝負3点・100〜104%→2点まで・100%未満→1点（100レースに足りなければ120日まで広げる）' }) + '\n');
  } catch (e) { console.log('units.json を書けなかった：' + e); }
  const pc1 = x => (x * 100).toFixed(1) + '%';
  const gTxt = gt ? `値段の見張り（版14）：前の日までの${gt.w}日（${gt.from}〜${gt.to}）の通知 ${gt.n}レースの「来る確率×確定オッズ」の平均（値段から見た見込みの回収）${pc1(gt.x)}（勝負レース ${gt.ns}レース・${gt.ns ? pc1(gt.xs) : '-'}）→ ${today}の勝負レースは${gt.cap}点まで` +
      '（104%以上で3点・100〜104%で2点・100%未満で1点。2022年3月〜2026年9月の60日の値は 真ん中112.0%・下5% 107.0%・一番低くて104.7%。実際の回収は、この値より平均2ポイントほど低い）' + (STRONG3_FROM ? '' : '。版14を貼るまでは、記録の点数には入れていない')
    : '値段の見張り（版14）：通知の記録がまだ100レースに足りない（足りるまで、勝負レースは STRONG_UNITS 点のまま）';
  // 勝ち幅がある見込み（edge_prior.json）：確かめから置いた「本当の回収」の見込み（平均・ばらつき）を、10月1日からの実際の成績で更新し、100%より上である見込みを出す
  let edgeTxt = '';
  try {
    const E = JSON.parse(fs.readFileSync(path.join(DIR, 'edge_prior.json'), 'utf8'));
    const X = S.filter(r => r['日付'] >= (E.from || '2026-10-01'));
    const su = X.reduce((a, r) => a + units(r), 0), su2 = X.reduce((a, r) => a + units(r) * units(r), 0), sr = X.reduce((a, r) => a + units(r) * Number(r['戻り']), 0);
    const phi = z => { const t = 1 / (1 + 0.2316419 * Math.abs(z)), d = 0.3989423 * Math.exp(-z * z / 2);
      const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return z > 0 ? 1 - p : p; };
    const p0 = phi((E.mean - 1) / E.sd);
    let pm = E.mean, ps = E.sd;
    if (su > 0) { const w0 = 1 / (E.sd * E.sd), w1 = su * su / (E.sigma * E.sigma * su2); pm = (E.mean * w0 + (sr / su) * w1) / (w0 + w1); ps = Math.sqrt(1 / (w0 + w1)); }
    edgeTxt = `勝ち幅がある見込み（この買い方の本当の回収が100%より上である見込み）：${(phi((pm - 1) / ps) * 100).toFixed(0)}%（確かめだけなら${(p0 * 100).toFixed(0)}%。` +
      (su > 0 ? `${E.from}からの実際の${su}点・回収${(sr / su * 100).toFixed(1)}%で更新。本当の回収の見立ては${(pm * 100).toFixed(1)}%前後` : 'まだ実際の成績がない') +
      '。1点の払戻のばらつきが大きいので、はっきりするまで数千点かかる。50%を切ったら、撤退ラインの前でも買い方を見直す）';
  } catch (e) { edgeTxt = ''; }
  // おまけ（★、版15）：★★の一歩手前（安定型・配当型・的中型のどれかが★以上で、どれも★★として選ばれない。安定型は来る確率25%以上）。4号艇がカド得意は外す（通知と同じ）。
  //   通知は版15を貼った日（Q12_OMAKE_FROM）から「見るだけ」で出す。ここでは10月1日からの全部を確定の preview の印で数える（記録だけ。買った分・撤退ラインには入れない）
  const OMAKE_FROM = process.env.Q12_OMAKE_FROM || '';
  const OMm = new Map();
  ['B', 'A', 'C'].forEach(k => (R[k] || []).forEach(r => {
    if (!ok(r) || !(r['印'] === '★' || r['印'] === '★★') || (k === 'B' && !(Number(r['的中見込み']) >= 0.25))) return;
    const key = r['日付'] + '|' + r['場'] + '|' + r['R'], u = OMm.get(key) || Object.assign({}, r, { 選ばれ方: '' });
    u['選ばれ方'] += (u['選ばれ方'] ? '・' : '') + TAG[k]; OMm.set(key, u);
  }));
  const SO = [...OMm.entries()].filter(([key, r]) => !Ufin.has(key) && !isCado(r)).map(([, r]) => r);
  const to = sum(SO), o7 = SO.filter(r => r['日付'] >= addDays(end, -6)), xo = SO.map(pxo).filter(Number.isFinite);
  const omTxt = `おまけ（★：★★の一歩手前、版15${OMAKE_FROM ? `・${OMAKE_FROM}から通知に「見るだけ」で出す` : 'を貼ると通知に「見るだけ」で出る'}。記録だけで、買った分・撤退ラインには入れない）：10月1日から ${to.n}レース・的中${to.hit}・回収${roi(to)}・${yen(to.ret - to.n)}（1点100円。直近7日 ${o7.length}レース・的中${sum(o7).hit}）。` +
    `値段から見た見込み（来る確率×確定オッズ）${xo.length ? pc1(xo.reduce((p, q) => p + q, 0) / xo.length) : '-'}。確かめでは1日5.3R・回収 2019 102.1%・2020〜21 98.7%・2022〜26 98.7%・2026年1〜9月 103.6%（もうけは無い。いまの値段では96%前後の見込み）`;
  const rulesTxt = !Y27S ? '' : (() => {
    const X = S.filter(r => r['日付'] >= Y27S && !strong0(r) && !summer(r)), nm = { 4: '④外の平均STが速い', 12: '⑫1・2号艇ともB級', 19: '⑲1号艇B1' }, f = { 4: isG4, 12: isBB, 19: isB1 };
    return `版18の候補（${Y27S}から。いまの勝負レースではないレースを3点にする形の成績。1点あたり）：` + Object.keys(nm).map(k => { const t = sum(X.filter(f[k])); return `${nm[k]} ${t.n}レース・的中${t.hit}・回収${roi(t)}（${RULES27.includes(k) ? '入れている' : '入れていない'}）`; }).join('・');
  })();
  const out = ['## いまの買い方（1=2お得レース通知：全部＝安定型・配当型・的中型、締切10:00〜20:50）', '',
    (t.n ? `この形で買った分（${FROM}〜${end}）：${t.n}レース・${tu.n}点（うち勝負レース${sum(S.filter(r => r['日付'] >= FROM && strong(r))).n}）・的中${t.hit}・回収${(tu.ret / tu.n * 100).toFixed(1)}%・損益${yen(tu.ret - tu.n)}（1点100円、勝負レースは${SU_TXT}・${J79}${TOPT}）` : `この形で買った分（${FROM}〜）：まだありません（毎朝7:20に前の日の分が入ります）`) +
      '。見込み：決まりを毎年、前の年までのデータだけで選び直す厳しい数え方（2023〜2026年9月）で回収109.5%・1か月+1,400円前後（いまの決まりの決め打ちなら111.1%・+1,800円）。ただし2026年は100〜105%。月ごとのぶれは大きい',
    `参考：その前（〜${addDays(FROM, -1)}）も同じ形で数えると ${t0.n}点・的中${t0.hit}・回収${roi(t0)}・${yen(t0.ret - t0.n)}。10月1日からの全部のうち安定型は ${tb.n}点・的中${tb.hit}・回収${roi(tb)}`,
    ...(CADO ? [`4号艇のきまり（版12：4号艇が展示で4コースに入り、4コースを得意なら買わない）：このきまりに当てはまる分は、10月1日からの全部で ${SC.length}レース・${sumU(SC).n}点・的中${sum(SC).hit}・回収${sumU(SC).n ? (sumU(SC).ret / sumU(SC).n * 100).toFixed(1) + '%' : '-'}（勝負${SU_TXT}で数える。確かめでは99%前後で、外してももうけはほぼ同じ・点数が15%減る）` +
      (CADO_FROM ? `。${CADO_FROM}から、この分は買った分に入れていない` : '。版12を貼るまでは、この分も買った分に入れている')] : []),
    ...(KYU ? [`級のきまり（版13：1・2号艇ともB級は勝負でなくても2点（${J79}）、1号艇B級・2号艇A級は勝負レースだけ買う）：10月1日からの全部で、2点目を足す分（2艇ともB級・勝負でない）${SK1.length}点・的中${sum(SK1).hit}・回収${roi(sum(SK1))}、買わない分（1号艇B級・2号艇A級・勝負でない）${SK2.length}点・的中${sum(SK2).hit}・回収${roi(sum(SK2))}（確かめ：足す分の回収109%前後・買わない分93〜97%）` +
      (KYU_FROM ? `。${KYU_FROM}から${KYU_TO ? addDays(KYU_TO, -1) + 'まで' : ''}、買った分はこのきまりで数えている${KYU_TO ? `（${KYU_TO}からは版14で使わない。見ていない2019年と10月の実際で効かなかったため）` : ''}` : '。版13を貼るまでは、買った分は今まで通り（このきまりは数えるだけ）')] : []),
    ...(R.W1 ? (() => { const X = R.W1.filter(r => ok(r) && r['印'] === '★★'), t1 = sum(X), last = X.filter(r => r['日付'] >= addDays(end, -6));
      return [`単勝1（記録だけ。1号艇の単勝を1点100円、★★・締切10:00〜20:50。2026-10-30 に見つけた）：10月1日から ${t1.n}点・的中${t1.hit}・回収${roi(t1)}・${yen(t1.ret - t1.n)}（直近7日 ${last.length}点・的中${sum(last).hit}）。確かめでは112%前後（1日2.5点・的中54%）。黒石では単勝を売っていないので買わない（1号艇の値付けの見張りとして記録だけ）`]; })() : []),
    ...(CAND ? (() => { const S9F = process.env.Q12_SEED9_FROM || '', C0 = '2026-11-01', key = r => r['日付'] + '|' + r['場'] + '|' + r['R'];
      const cnt = (a, b) => { const X = S.filter(r => r['日付'] >= a && r['日付'] <= b), days = new Set([...CAND.values()].filter(c => c['日付'] >= a && c['日付'] <= b).map(c => c['日付']));
        const Y = X.filter(r => days.has(r['日付'])), h = Y.filter(r => CAND.has(key(r))).length; return [h, Y.length]; };
      const pc = ([h, n]) => n ? `${h}/${n}（${(h / n * 100).toFixed(0)}%）` : 'まだ無い';
      return [`今日の候補（朝9時すぎの上位15）に入っていた買った★★の通知：` + (S9F ? `版16（${S9F}から、9本の★★を答えにした候補）${pc(cnt(S9F, end))}・その前（${C0}〜${addDays(S9F, -1)}）${pc(cnt(C0, addDays(S9F, -1)))}` : `${C0}から ${pc(cnt(C0, end))}`) +
        `。確かめ（2025〜26年）では、3本のときの候補で約72%、版16の候補で約76%が入る見込み`]; })() : []),
    ...(() => {                                          // 版18：朝のメールの「自分で1=2を買うなら」の一覧の成績（hid.js が足す own_年.csv。1か2号艇の返還を除く）
      const X = fs.readdirSync(DIR).filter(f => /^own_\d{4}\.csv$/.test(f)).sort().flatMap(f => fs.readFileSync(path.join(DIR, f), 'utf8').trim().split('\n').slice(1).map(l => l.split(','))).filter(a => a[7] !== '返還'); if (!X.length) return [];
      const BK = new Set(S.map(r => r['日付'].replace(/-/g, '') + '|' + Number(r['場']) + '|' + Number(r['R']))), d = X.map(a => a[0]).sort(), f8 = x => `${x.slice(0, 4)}-${x.slice(4, 6)}-${x.slice(6, 8)}`;
      const g = L => { const n = L.length, h = L.filter(a => Number(a[7]) > 0).length, q = L.reduce((c, a) => c + Number(a[7]), 0); return n ? `${n}レース・的中${h}（${(h / n * 100).toFixed(0)}%）・回収${(q / n * 100).toFixed(1)}%` : 'まだ無い'; };
      return [`朝の「自分で1=2を買うなら」の一覧（${f8(d[0])}〜${f8(d[d.length - 1])}、2連複1=2を1点ずつ全部買った場合。本線の損益には入れない）：★★の通知が来なかった分 ${g(X.filter(a => !BK.has(a[0] + '|' + Number(a[1]) + '|' + Number(a[2]))))}・全部 ${g(X)}。確かめ（2021〜26年）では、通知を除いた分の的中35%前後・回収約94%`]; })(),
    omTxt,
    ...(PV ? (() => { const PF = '2026-10-25', a = [...Upv.values()].filter(r => r['日付'] >= PF && PV.has(r['日付'] + '|' + r['場'] + '|' + r['R'])), b = [...Ufin.values()].filter(r => r['日付'] >= PF && PV.has(r['日付'] + '|' + r['場'] + '|' + r['R']));
      const both = a.filter(r => Ufin.has(r['日付'] + '|' + r['場'] + '|' + r['R'])).length, ua = sumU(a), ub = sumU(b);
      return [`気象のずれの見張り（${PF}から、公式の preview の記録があるレース）：公式の preview（締切16分前ごろの気象＝版12の通知と同じ）で選ぶと ${a.length}レース・${ua.n}点・的中${sum(a).hit}・回収${ua.n ? (ua.ret / ua.n * 100).toFixed(1) + '%' : '-'}、確定の preview（確かめと同じ）で選ぶと ${b.length}レース・${ub.n}点・的中${sum(b).hit}・回収${ub.n ? (ub.ret / ub.n * 100).toFixed(1) + '%' : '-'}（同じレース ${both}）。確かめにずれを足すと回収は2ポイントほど下がる見込み（第16章「版12」）${WXF ? `。${WXF}からは、通知がそのレースの気象に変わるのを待って選ぶので、どちらも確定の気象` : ''}`]; })() : []),
    ...(CADO_FROM && PV ? [`版12（${CADO_FROM}から）は、通知と同じく公式の直前情報の preview（展示を見つけたとき・締切16分前ごろの気象）で印を出して数えている（その記録が無いレースは v1 の確定した preview）。${CADO_FROM}からの買った分のうち公式の preview で選んだもの ${S.filter(r => r['日付'] >= CADO_FROM && r['公式']).length}レース`] : []),
    `勝負レース（お得度${STRONG.toFixed(2)}以上${SEED9_FROM ? `（${SEED9_FROM}から乱数9本の版16で${STRONG9.toFixed(3)}以上）` : ''}・または来る確率${Math.round(SWEET[0] * 100)}〜${Math.round(SWEET[1] * 100)}%、${SU_TXT}で買う・${J79}）：10月1日からの全部で ${ts.n}点・的中${ts.hit}・回収${roi(ts)}（確かめでは1日1.3R・回収118%前後。外れが続くこともある）。` +
      `勝負レースを${SU_TXT}にした損益は、` + (t.n ? `${FROM}からで ${yen(tu.ret - tu.n)}（全部1点なら ${yen(t.ret - t.n)}）・` : '') + `10月1日からの全部で ${yen(tsu.ret - tsu.n)}（全部1点なら ${yen(sum(S).ret - S.length)}）`, gTxt,
    ...(ONLY_FROM ? [`勝負レースだけ（通知の ONLY_STRONG、${ONLY_FROM}から）：この日からの買った分は勝負レースだけ。知らせなかった勝負でないレースは ${SG.filter(r => r['日付'] >= ONLY_FROM && !strong(r)).length}レース・回収${roi(sum(SG.filter(r => r['日付'] >= ONLY_FROM && !strong(r))))}`] : []), ...(rulesTxt ? [rulesTxt] : []), ...(lineTxt ? [lineTxt] : []), ...(edgeTxt ? [edgeTxt] : []), '',
    `| 月 | 点 | 的中 | 回収 | 損益（1点100円） | 勝負レース | 勝負レースを${SU_TXT}（${J79}）にした損益 |`, '| --- | --- | --- | --- | --- | --- | --- |'];
  [...new Set(S.map(r => r['日付'].slice(0, 7)))].sort().forEach(m => { const X = S.filter(r => r['日付'].startsWith(m)), u = sum(X), w = sum(X.filter(strong)), uu = sumU(X);
    out.push(`| ${m} | ${u.n} | ${u.hit} | ${roi(u)} | ${yen(u.ret - u.n)} | ${w.n}点・的中${w.hit} | ${yen(uu.ret - uu.n)} |`); });
  const from = addDays(end, -6), last = S.filter(r => r['日付'] >= from);
  out.push('', `直近7日（${from}〜${end}）のレース（選ばれ方：安定型・配当型・的中型のどれで選ばれたか。お得度1.10以上・または来る確率25〜32%は勝負レースで${SU_TXT}、${J79}）`, '');
  if (!last.length) out.push('（この7日はありませんでした）');
  else {
    out.push('| 日付 | 場 | R | 締切 | 選ばれ方 | お得度 | 点 | 来る確率 | 結果 | 払戻（100円） |', '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |');
    last.forEach(r => out.push(`| ${r['日付'].slice(5)} | ${r['場名']} | ${r['R']} | ${r['締切']} | ${r['選ばれ方']}${isCado(r) ? '（4号艇カド得意）' : ''}${kbOf(r) ? '（B級2艇）' : ''}${kaOf(r) ? '（1号艇B級・2号艇A級）' : ''} | ${r['強さ'].toFixed(3)} | ${units(r)} | ${r['的中見込み'] !== undefined && r['的中見込み'] !== '' ? Math.round(Number(r['的中見込み']) * 100) + '%' : '-'} | ${r['結果']} | ${Math.round(Number(r['戻り']) * 100)}円 |`));
  }
  const lastC = SC.filter(r => r['日付'] >= from && CADO_FROM && r['日付'] >= CADO_FROM);
  if (lastC.length) out.push('', '4号艇がカド得意で買わなかったレース（この7日）：' + lastC.map(r => `${r['日付'].slice(5)} ${r['場名']}${r['R']}R ${r['結果']}${r['結果'] === '的中' ? Math.round(Number(r['戻り']) * 100) + '円×' + units(r) : ''}`).join('、'));
  const lastK = SK2.filter(r => r['日付'] >= from && kyuOn(r));
  if (lastK.length) out.push('', '1号艇B級・2号艇A級で勝負でないので買わなかったレース（この7日）：' + lastK.map(r => `${r['日付'].slice(5)} ${r['場名']}${r['R']}R ${r['結果']}${r['結果'] === '的中' ? Math.round(Number(r['戻り']) * 100) + '円' : ''}`).join('、'));
  out.push('');
  return out;
}
(async () => {
  const end = addDays(jstToday(), -1);
  const parts = ['# 1=2お得レース通知の記録', '', '通知の買い方は、2026-10-23から「全部」（安定型・配当型・的中型のどれかが★★、締切10:00〜20:50）を全部買う形（オッズで見送らない。10-22までは安定型だけ）。お得度1.10以上・または来る確率25〜32%は勝負レースで2点（' + (process.env.Q12_STRONG3_FROM ? process.env.Q12_STRONG3_FROM + 'から3点・版14。' : '') + '7〜9月は1点）。' + (process.env.Q12_Y2027_FROM ? process.env.Q12_Y2027_FROM + 'から版18（2027年の機械）：お得度の線は1.075' + ((process.env.Q12_RULES27 || '').includes('4') ? '・外の艇の平均STが0.02以上速い★★も勝負レース' : '') + ((process.env.Q12_RULES27 || '').includes('12') ? '・1・2号艇ともB級も3点' : '') + ((process.env.Q12_TOP27 || '') ? '・お得度1.13以上は5点（7〜9月は使わない）' : '') + ((process.env.Q12_SUMMER27 || '') === '3' ? '・7〜9月も3点' : '') + '。' : '') + '名前は2026-10-23に付け直した（お得度＝線との比、来る確率＝的中見込み、安定型＝B・頭打ち10倍、配当型＝A・いまの戻りモデル、的中型＝C・頭打ち6倍）。「確定オッズで期待値…」の行は、買うときには分からない確定オッズで見た参考。', ''];
  const ROWS = {};   // いちばん上の「いまの買い方」に使う各モデルの行
  const NEWB = [];                                    // 版18：隠れた率の機械の券（2-1・4-5）の記録
  const HID = CFG.some(c => c.hid) && process.env.Q12_Y2027_FROM ? require(path.join(DIR, 'hid.js')) : null, HT = {}, OPV = {};
  const hidT = (d, J) => { const k = d.replace(/-/g, ''); if (!HT[k]) HT[k] = HID.makeToday(k, J); return HT[k]; };   // その日の朝の表（その日より前の記録だけから作り直す。通知が読む hid_today.json と同じ）
  const offi = d => { if (!OPV[d]) { const m = OPV[d] = new Map(), f = path.join(DIR, 'before', `pv_${d.replace(/-/g, '')}.jsonl`); if (fs.existsSync(f)) for (const l of fs.readFileSync(f, 'utf8').split('\n').filter(x => x)) { try { const o = JSON.parse(l); m.set(o.v + '|' + o.rno, o.preview); } catch (e) { /* 読めない行は飛ばす */ } } } return OPV[d]; };
  for (const c of CFG) {
    if (c.hid && !HID) continue;                      // 隠れた率の券は、版18の日付（Q12_Y2027_FROM）が入ってから記録する
    const M = JSON.parse(fs.readFileSync(path.join(DIR, c.file), 'utf8'));
    const PM = c.hit ? JSON.parse(fs.readFileSync(path.join(DIR, c.hit), 'utf8')) : null;   // 来る確率のモデル
    // 版18（2027年のモデル、q12.yml の Q12_Y2027_FROM の日から）：models.json の file2027・hit2027 があれば、その日からはそれで記録する（前の日の記録は変えない）
    const Y27 = process.env.Q12_Y2027_FROM || '';
    const M27 = (Y27 && c.file2027) ? JSON.parse(fs.readFileSync(path.join(DIR, c.file2027), 'utf8')) : null;
    const PM27 = (Y27 && c.hit2027) ? JSON.parse(fs.readFileSync(path.join(DIR, c.hit2027), 'utf8')) : null;
    const head = (c.hit ? HEAD.concat(['的中見込み']) : HEAD).concat([ODDS_COL]);
    fs.readdirSync(DIR).filter(x => new RegExp('^' + c.csv + '_\\d{4}\\.csv$').test(x)).forEach(x => migrate(path.join(DIR, x), head));
    const done = new Set(readAll(c.csv).map(r => r['日付']));
    let d = c.hid ? process.env.Q12_Y2027_FROM : c.start, added = 0;
    while (d <= end) {
      if (!done.has(d)) {
        const J = await loadDay(d);
        if (J) {
          const rows = [];
          for (const S of Object.values((J.programs || {}).stadiums || {})) for (const r of Object.values(S.races || {})) {
            const u27 = !!(M27 && d >= Y27); let ro = r;
            if (c.hid) { const op = offi(d).get(r.stadium_number + '|' + r.race_number); ro = Object.assign({}, r, op ? { preview: wxFin(d, r, op) } : {}); ro.hid_ = HID.apply(ro, hidT(d, J)); }   // 展示は通知と同じ公式の preview（無ければ v1）
            const s = Q12.score(u27 ? M27 : M, ro, u27 ? (PM27 || PM) : PM);
            if (!s) continue;
            const oc = outcome(r, c) || ['中止', 0];
            const mark = s.tier === 2 ? '★★' : s.tier === 1 ? '★' : (s.absent12 ? '欠場' : '');
            rows.push([d, r.stadium_number, VN[r.stadium_number] || '', r.race_number, String(r.closed_at || '').slice(11, 16), mark,
              s.mean.toFixed(4), s.ratio[0].toFixed(4), s.ratio[1].toFixed(4), ...s.preds.slice(0, 3).map(x => x.toFixed(4)), oc[0], oc[1],   // 版18：9本のモデルでも列は p0〜p2 の3つのまま
              ...(PM ? [s.hitp.toFixed(4)] : []), ''].join(','));
          }
          rows.sort();
          const f = path.join(DIR, `${c.csv}_${d.slice(0, 4)}.csv`);
          if (!fs.existsSync(f)) fs.writeFileSync(f, head.join(',') + '\n');
          const hd0 = fs.readFileSync(f, 'utf8').split('\n')[0];
          if (hd0 !== head.join(',')) throw new Error(`${f} の列が違う（${hd0}）。ファイルを作り直してから動かす`);   // 列のずれた行を足さない
          fs.appendFileSync(f, rows.map(s => s + '\n').join(''));
          added += rows.length;
          console.log(c.label, d, 'レース', rows.length, '★★', rows.filter(s => s.includes(',★★,')).length, '★', rows.filter(s => s.includes(',★,')).length);
        } else console.log(c.label, d, 'ファイルなし');
      }
      d = addDays(d, 1);
    }
    await fillOdds(c, end);
    const all = readAll(c.csv);
    if (c.key === '12') ROWS.A = all; if (c.key === '12c10') ROWS.B = all; if (c.key === '12c6') ROWS.C = all; if (c.key === 'w1') ROWS.W1 = all;
    if (c.hid) { NEWB.push({ c, rows: all }); console.log(c.label, '足した行', added); continue; }   // 新しい券は summary の上の短い表だけ
    parts.push(...section(c, (M27 && end >= Y27) ? M27 : M, all, (M27 && end >= Y27) ? (PM27 || PM) : PM));
    console.log(c.label, '足した行', added);
  }
  // 版12の通知と同じ判断：公式の直前情報の preview（q12/before/pv_日付.jsonl、展示を見つけたとき）で3つの型の印を出す → q12/record_pv_年.csv（2026-10-25から）
  let PV = null;
  try {
    const rd = f => JSON.parse(fs.readFileSync(path.join(DIR, f), 'utf8'));
    const MA = rd('model_2026A.json'), MB = rd('model_2026A_c10.json'), MC = rd('model_2026A_c6.json'), PMh = rd('model_2026A_hit.json');
    // 版16（乱数9本）：はっさくさんが貼った日（q12.yml の Q12_SEED9_FROM）から、通知と同じ9本の機械（model_2026A9*.json）で印を出す。来る確率のモデルは同じ
    const S9 = process.env.Q12_SEED9_FROM || ''; let N9 = null;
    const nine = () => N9 || (N9 = [rd('model_2026A9.json'), rd('model_2026A9_c10.json'), rd('model_2026A9_c6.json')]);
    const Y27P = process.env.Q12_Y2027_FROM || ''; let N27 = null, P27 = null;   // 版18：2027年の日は2027年のモデル
    const n27 = () => N27 || (N27 = [rd('model_2027A9.json'), rd('model_2027A9_c10.json'), rd('model_2027A9_c6.json')]);
    const ph27 = () => P27 || (P27 = rd('model_2027_hit.json'));
    const c12 = CFG.find(c => c.key === '12');
    const PH = ['日付', '場', '場名', 'R', '締切', '配当', '配当比', '安定', '安定比', '的中', '的中比', '来る確率', '結果', '戻り'];
    const done = new Set(readAll('record_pv').map(r => r['日付']));
    const mk = s => s.tier === 2 ? '★★' : s.tier === 1 ? '★' : (s.absent12 ? '欠場' : '');
    for (let d = process.env.Q12_PV_START || '2026-10-25'; d <= end; d = addDays(d, 1)) {   // Q12_PV_START は確かめ用
      if (done.has(d)) continue;
      const f = path.join(DIR, 'before', `pv_${d.replace(/-/g, '')}.jsonl`), hasF = fs.existsSync(f), is9 = !!(S9 && d >= S9);
      if (!hasF && !is9) continue;
      const J = await loadDay(d); if (!J) continue;
      const S = (J.programs || {}).stadiums || {}, rows = [], seen = new Set();
      const is27 = !!(Y27P && d >= Y27P), [ma, mb, mc] = is27 ? n27() : is9 ? nine() : [MA, MB, MC], ph = is27 ? ph27() : PMh;
      const add = (r, ro) => {
        const a = Q12.score(ma, ro, null), b = Q12.score(mb, ro, ph), c = Q12.score(mc, ro, null); if (!a || !b || !c) return false;
        const oc = outcome(r, c12) || ['中止', 0];
        rows.push([d, r.stadium_number, VN[r.stadium_number] || '', r.race_number, String(r.closed_at || '').slice(11, 16), mk(a), a.ratio[1].toFixed(4), mk(b), b.ratio[1].toFixed(4), mk(c), c.ratio[1].toFixed(4), b.hitp.toFixed(4), oc[0], oc[1]].join(','));
        return true;
      };
      if (hasF) for (const line of fs.readFileSync(f, 'utf8').split('\n').filter(x => x)) {
        let o; try { o = JSON.parse(line); } catch (e) { continue; }
        const r = ((S[String(o.v)] || {}).races || {})[String(o.rno)]; if (!r) continue;
        if (add(r, Object.assign({}, r, { preview: wxFin(d, r, o.preview) }))) seen.add(String(o.v) + '|' + String(o.rno));
      }
      // 版16の日（Q12_SEED9_FROM から）：公式の preview が取れなかったレース（12/11〜13 は GitHub の予約が何時間も遅れて q12-before が夜にしか動かなかった）は、
      // v1 の preview（締切のあとに出そろったもの）で、通知と同じ9本の機械の印を出す。そうしないと、その日の買った分が3本の機械の印（record_*.csv）で数えられてしまう
      if (is9) {
        let nv = 0;
        for (const Sx of Object.values(S)) for (const r of Object.values(Sx.races || {})) {
          if (!r.preview || seen.has(String(r.stadium_number) + '|' + String(r.race_number))) continue;
          if (add(r, r)) nv++;
        }
        if (nv) console.log('公式の preview が無いレースを v1 の preview で（版16の9本）', d, nv);
      }
      if (!rows.length) continue;
      const g = path.join(DIR, `record_pv_${d.slice(0, 4)}.csv`);
      if (!fs.existsSync(g)) fs.writeFileSync(g, PH.join(',') + '\n');
      fs.appendFileSync(g, rows.map(x => x + '\n').join(''));
      console.log('公式の preview の印', d, 'レース', rows.length, '★★（どれか）', rows.filter(x => x.includes(',★★,')).length);
    }
    PV = new Map(readAll('record_pv').map(r => [r['日付'] + '|' + r['場'] + '|' + r['R'], r]));
  } catch (e) { console.log('公式の preview の印：' + e); }
  // 4号艇のきまり（版12）：4号艇が展示で4コース・前の365日に4コースから10走以上のレースの判定を q12/cado_年.csv に足す（2026-10-01から。コースの記録は course4.js）
  let CADO = null;
  try {
    const curve = JSON.parse(fs.readFileSync(path.join(DIR, 'course4_curve.json'), 'utf8'));
    const CH = ['日付', '場', 'R', '4号艇', '全国勝率', '出走', '2着以内', '2連対率', 'ふつう', 'ずれ', '得意'];
    const done = new Set(readAll('cado').map(r => r['日付']));
    for (let d = '2026-10-01'; d <= end; d = addDays(d, 1)) {
      if (done.has(d)) continue;
      const y8 = d.replace(/-/g, '');
      if (!fs.existsSync(path.join(DIR, 'course', C4.addDays8(y8, -1) + '.csv'))) { console.log('4号艇のきまり', d, 'コースの記録がまだ無い'); continue; }
      const J = await loadDay(d); if (!J) continue;
      const { R } = C4.windowStats(y8, 4), rows = [];
      for (const S of Object.values((J.programs || {}).stadiums || {})) for (const r of Object.values(S.races || {})) {
        const j = C4.judge(r, R, curve); if (!j) continue;
        rows.push([d, r.stadium_number, r.race_number, j.reg, j.natw, j.n, j.top2, j.w2.toFixed(4), j.normal.toFixed(4), j.d.toFixed(4), j.skip ? 1 : 0].join(','));
      }
      if (!rows.length) continue;
      rows.sort((a, b) => { const x = a.split(','), z = b.split(','); return (+x[1] - +z[1]) || (+x[2] - +z[2]); });
      const f = path.join(DIR, `cado_${d.slice(0, 4)}.csv`);
      if (!fs.existsSync(f)) fs.writeFileSync(f, CH.join(',') + '\n');
      fs.appendFileSync(f, rows.map(x => x + '\n').join(''));
      console.log('4号艇のきまり', d, '判定', rows.length, '得意', rows.filter(x => x.endsWith(',1')).length);
    }
    CADO = new Map(readAll('cado').map(r => [r['日付'] + '|' + r['場'] + '|' + r['R'], r]));
  } catch (e) { console.log('4号艇のきまり：' + e); }
  // 級のきまり（版13）：全レースの1号艇・2号艇の級（rank_number：1＝A1・2＝A2・3＝B1・4＝B2）を q12/kyu_年.csv に足す（2026-10-01から）
  let KYU = null;
  try {
    const KH = ['日付', '場', 'R', '1号艇', '2号艇'];
    const done = new Set(readAll('kyu').map(r => r['日付']));
    for (let d = '2026-10-01'; d <= end; d = addDays(d, 1)) {
      if (done.has(d)) continue;
      const J = await loadDay(d); if (!J) continue;
      const rows = [];
      for (const S of Object.values((J.programs || {}).stadiums || {})) for (const r of Object.values(S.races || {})) {
        const B = r.racers || {}, a = Number((B['1'] || {}).rank_number), b = Number((B['2'] || {}).rank_number);
        rows.push([d, r.stadium_number, r.race_number, a >= 1 && a <= 4 ? a : '', b >= 1 && b <= 4 ? b : ''].join(','));
      }
      if (!rows.length) continue;
      rows.sort((x, z) => { const p = x.split(','), q = z.split(','); return (+p[1] - +q[1]) || (+p[2] - +q[2]); });
      const f = path.join(DIR, `kyu_${d.slice(0, 4)}.csv`);
      if (!fs.existsSync(f)) fs.writeFileSync(f, KH.join(',') + '\n');
      fs.appendFileSync(f, rows.map(x => x + '\n').join(''));
      console.log('級のきまり', d, 'レース', rows.length);
    }
    KYU = new Map(readAll('kyu').map(r => [r['日付'] + '|' + r['場'] + '|' + r['R'], r]));
  } catch (e) { console.log('級のきまり：' + e); }
  // 外の平均ST（版18の候補④）：2027年の日（Q12_Y2027_FROM）から、全レースの「1コースの艇の平均ST −（4〜6コースの一番速い平均ST）」を 1/100秒の整数で q12/gai_年.csv に足す。
  //   コースは通知と同じ公式の preview（q12/before）、無いレースは v1 の preview。通知の outST_ と同じ数え方（平均STが無い選手は数えない。分からなければ空）
  let GAI = null;
  try {
    const Y27G = process.env.Q12_Y2027_FROM || '', GH = ['日付', '場', 'R', '1コースの平均ST', '外の一番速い平均ST', '差'];
    const done = new Set(readAll('gai').map(r => r['日付']));
    if (Y27G) for (let d = Y27G; d <= end; d = addDays(d, 1)) {
      if (done.has(d)) continue;
      const J = await loadDay(d); if (!J) continue;
      const f0 = path.join(DIR, 'before', `pv_${d.replace(/-/g, '')}.jsonl`), OP = new Map(), rows = [];
      if (fs.existsSync(f0)) for (const line of fs.readFileSync(f0, 'utf8').split('\n').filter(x => x)) { try { const o = JSON.parse(line); OP.set(String(o.v) + '|' + String(o.rno), o.preview); } catch (e) { /* 読めない行は飛ばす */ } }
      for (const S of Object.values((J.programs || {}).stadiums || {})) for (const r of Object.values(S.races || {})) {
        const pv = ((OP.get(String(r.stadium_number) + '|' + String(r.race_number)) || r.preview || {}).racers) || {}, B = r.racers || {}; let a1 = null, mn = null;
        for (let k = 1; k <= 6; k++) {
          const c = Number((pv[String(k)] || {}).course_number), a = Number((B[String(k)] || {}).average_start_timing);
          if (!(a > 0)) continue;
          const h = Math.round(a * 100);
          if (c === 1) a1 = h; else if (c >= 4 && c <= 6 && (mn === null || h < mn)) mn = h;
        }
        rows.push([d, r.stadium_number, r.race_number, a1 === null ? '' : a1, mn === null ? '' : mn, a1 === null || mn === null ? '' : a1 - mn].join(','));
      }
      if (!rows.length) continue;
      rows.sort((x, z) => { const p = x.split(','), q = z.split(','); return (+p[1] - +q[1]) || (+p[2] - +q[2]); });
      const f = path.join(DIR, `gai_${d.slice(0, 4)}.csv`);
      if (!fs.existsSync(f)) fs.writeFileSync(f, GH.join(',') + '\n');
      fs.appendFileSync(f, rows.map(x => x + '\n').join(''));
      console.log('外の平均ST', d, 'レース', rows.length, '0.02以上速い', rows.filter(x => { const g = x.split(',')[5]; return g !== '' && Number(g) >= 2; }).length);
    }
    GAI = new Map(readAll('gai').map(r => [r['日付'] + '|' + r['場'] + '|' + r['R'], r]));
  } catch (e) { console.log('外の平均ST：' + e); }
  // 今日の候補（2026-12-12、はっさくさんの「朝の候補の確率が高い方が嬉しい」→ 版16）：毎日、その日の締切10:00〜20:50の全レースを、通知と同じ今日の候補のモデルで
  // 並べた上位15を q12/cand_年.csv に足す（2026-11-01から。Q12_SEED9_FROM の日からは9本の★★を答えにしたモデル）。summary で、買った★★がいくつ入っていたかを数える
  let CAND = null;
  try {
    const rd = f => JSON.parse(fs.readFileSync(path.join(DIR, f), 'utf8'));
    const S9 = process.env.Q12_SEED9_FROM || ''; let CM3 = null, CM9 = null, CM27 = null; const Y27C = process.env.Q12_Y2027_FROM || '';   // 版18：2027年の日は2027年の候補のモデル
    const CH = ['日付', '場', 'R', '締切', '順位', '確率', 'モデル'];
    const done = new Set(readAll('cand').map(r => r['日付']));
    for (let d = '2026-11-01'; d <= end; d = addDays(d, 1)) {
      if (done.has(d)) continue;
      const had = dayCache[d] !== undefined;   // はじめての日は11月からまとめて読むので、使ったら手放す（ほかの段がもう読んだ日はそのまま）
      const J = await loadDay(d); if (!had) delete dayCache[d]; if (!J) continue;
      const nine = !!(S9 && d >= S9), CM = (Y27C && d >= Y27C) ? (CM27 || (CM27 = rd('model_2027_cand9.json'))) : nine ? (CM9 || (CM9 = rd('model_2026_cand9.json'))) : (CM3 || (CM3 = rd('model_2026_cand.json')));
      const L = [];
      for (const S of Object.values((J.programs || {}).stadiums || {})) for (const r of Object.values(S.races || {})) {
        const t = String(r.closed_at || '').slice(11, 16); if (!(t >= '10:00' && t <= '20:50')) continue;
        const ro = Object.assign({}, r); delete ro.preview;   // 朝（展示の前）の形。通知の朝の候補と同じ
        const p = Q12.hitProb(CM, Q12.features(ro).F); if (!(p >= 0)) continue;
        L.push([r.stadium_number, r.race_number, t, p]);
      }
      if (!L.length) continue;
      L.sort((x, z) => z[3] - x[3]);
      const rows = L.slice(0, 15).map((x, i) => [d, x[0], x[1], x[2], i + 1, x[3].toFixed(4), nine ? 'cand9' : 'cand'].join(','));
      const f = path.join(DIR, `cand_${d.slice(0, 4)}.csv`);
      if (!fs.existsSync(f)) fs.writeFileSync(f, CH.join(',') + '\n');
      fs.appendFileSync(f, rows.map(x => x + '\n').join(''));
      console.log('今日の候補', d, CM.name);
    }
    CAND = new Map(readAll('cand').map(r => [r['日付'] + '|' + r['場'] + '|' + r['R'], r]));
  } catch (e) { console.log('今日の候補：' + e); }
  if (ROWS.B) parts.splice(4, 0, ...topU(ROWS, end, CADO, PV, KYU, CAND, GAI), ...newBets(NEWB), ...ngPart());
  parts.push(`最終更新：${new Date(Date.now() + 9 * 3600e3).toISOString().slice(0, 16).replace('T', ' ')}（日本時間）`);
  fs.writeFileSync(path.join(DIR, 'summary.md'), parts.join('\n') + '\n');
})().catch(e => { console.error(e); process.exit(1); });
