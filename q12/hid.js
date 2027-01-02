// 出走表に載っていない「隠れた率」（2026-12-26、2連単2-1・1-6・4-5 の機械の材料）を、毎朝その日の全レースについて作る。学習の hid_feat.py・sasare_feat.py と同じ数え方
//   日ごとの記録 q12/hid/YYYYMMDD.csv（backfill_hid.py の説明と同じ形）→ 今日の表 q12/hid_today.json
//   今日の表：keys＝率の名前、lane＝その率の艇（1〜6）、kind＝c（その艇が展示で枠番と同じコースのときだけ使う）・e（今日の展示順位からこの数を引いて使う）・a（そのまま使う）、R：'場-R' → { g：6艇の選手番号, x：率 }
//   node q12/hid.js fill [日] … 前の20日のうち足りない日を v1 から足して、今日の表を作る（毎朝 Actions）／ table 日 … その日の表だけ
const fs = require('fs'), path = require('path');
const DIR = process.env.HID_DIR || __dirname, RD = path.join(DIR, 'hid'), DAYS = 365, K = 20, MDAYS = 90, MK = 15;
const C = JSON.parse(fs.readFileSync(path.join(DIR, 'hid_const.json'), 'utf8'));   // 2017〜18年の全体の率
const KEYS = JSON.parse(fs.readFileSync(path.join(DIR, 'hid_keys.json'), 'utf8')); // 使う率（隠_ の46種と、2-1 の4つ）
// 1-2を見送るしるし（2026-12-26「1ー2を買うべきではない条件を精査して」「足してもいい」、deme12_ng*.py）：朝に分かる7つ。線は 2019〜2022年の全レースで決めた値のまま動かさない
//   優勝戦（来ても安い）／1号艇：55歳以上・56kg以上・1コース1着率35%未満（前の365日に8走以上）・1コースでST0.20以上の率（上10%）／2号艇：2コースで2着に残る率（下10%）／4号艇：4コースのまくり勝ちの率（上10%）
//   → ng_today.json（通知の朝のメールが読む）。node q12/hid.js fill のとき、Q12_NG_FROM（版18を貼った日）から前の日までの結果も q12/ng_年.csv に足す（一覧が効いているかを summary.md で見る）
const NGT = { age: 55, wt: 56, w1: .35, n1: 8, late: 0.3624839186668396, second: 0.17870964109897614, makuri: 0.08888726681470871 };
const V1 = 'https://boatraceopenapi.github.io/api/v1/', UA = 'boat-oriten (+https://github.com/hassak0408/boat-oriten)';
const addDays8 = (ymd, n) => { const t = new Date(Date.UTC(+ymd.slice(0, 4), +ymd.slice(4, 6) - 1, +ymd.slice(6, 8))); t.setUTCDate(t.getUTCDate() + n); return t.toISOString().slice(0, 10).replace(/-/g, ''); };
const today8 = () => new Date(Date.now() + 9 * 3600e3).toISOString().slice(0, 10).replace(/-/g, '');
const num = x => (x === null || x === undefined || x === '') ? NaN : (isFinite(Number(x)) ? Number(x) : NaN);
function ranks(ext) { return ext.map((x, i) => !(x > 0) ? NaN : 1 + ext.filter((y, j) => y > 0 && (y < x || (y === x && j < i))).length); }   // 展示タイムの順位（同じ値は枠の内側が上）
const races = J => Object.values(((J || {}).programs || {}).stadiums || {}).flatMap(S => Object.values(S.races || {}));
function extract(J) {                                              // v1 の1日ファイル → 日ごとの記録の行
  const out = [], z = {}; let n = 0;
  for (const r of races(J)) {
    const v = Number(r.stadium_number), P = r.racers || {}, Q = ((r.preview || {}).racers) || {}, X = ((r.result || {}).racers) || {}, t = num((r.result || {}).technique_number);
    for (let b = 1; b <= 6; b++) { const o = z[v] || (z[v] = [0, 0]); o[1]++; if (num((P[b] || {}).motor_top_2_percent) === 0) o[0]++; }
    const er = ranks([1, 2, 3, 4, 5, 6].map(b => num((Q[b] || {}).exhibition_time))), w = [1, 2, 3, 4, 5, 6].filter(b => num((X[b] || {}).place_number) === 1), known = w.length === 1 && t >= 1; if (known) n++;
    if (!Object.keys(X).length) continue;
    const f = [v, Number(r.race_number), known ? (num(X[w[0]].course_number) || -1) : 0, t >= 1 ? t : 0];
    for (let b = 1; b <= 6; b++) {
      const p = P[b] || {}, x = X[b] || {}, s = num(x.start_timing), a = [num(p.number), num(x.course_number), num(x.place_number), (s > -0.2 && s < 0.8) ? s.toFixed(2) : NaN, er[b - 1], num(p.rank_number), num(p.motor_number)];
      f.push(...a.map(y => (typeof y === 'number' && isNaN(y)) ? '' : y));
    }
    out.push(f);
  }
  out.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return { n, text: HEAD + '\n' + out.map(x => x.join(',') + '\n').join('') + Object.keys(z).map(Number).sort((a, b) => a - b).map(v => `Z,${v},${(z[v][0] / z[v][1]).toFixed(4)}\n`).join('') };
}
const HEAD = 'v,rno,wc,tech,' + [1, 2, 3, 4, 5, 6].map(b => ['reg', 'crs', 'pl', 'st', 'er', 'cls', 'mn'].map(k => k + b).join(',')).join(',');
function readDay(ymd) {
  const f = path.join(RD, ymd + '.csv'); if (!fs.existsSync(f)) return null; const R = [], Z = {};
  for (const l of fs.readFileSync(f, 'utf8').split('\n').slice(1)) { if (!l) continue; const a = l.split(','); if (a[0] === 'Z') { Z[a[1]] = Number(a[2]); continue; } R.push(a.map(x => x === '' ? NaN : Number(x))); }
  return { R, Z };
}
function book(day) {                                              // その日の前の365日を数える
  const crsB = {}, all = {}, mot = {}, hot = {}, T = {};
  for (let i = DAYS; i >= 1; i--) {
    const d = addDays8(day, -i), D = readDay(d); if (!D) continue; T[i] = D;
    for (const v in D.Z) if (D.Z[v] >= .5) (hot[v] || (hot[v] = [])).push(-i);
  }
  return { crsB, all, mot, hot, T };
}
function makeToday(day, J) {
  const B = book(day), CB = {}, AB = {}, MB = {}, LAST = {}, RC = {};   // RC＝選手ごとの1コースの [走った数・1着]（course_feat.py と同じ数え方：着がついたものだけ）
  const todayZ = {}; for (const r of races(J)) for (let b = 1; b <= 6; b++) { const o = todayZ[r.stadium_number] || (todayZ[r.stadium_number] = [0, 0]); o[1]++; if (num(((r.racers || {})[b] || {}).motor_top_2_percent) === 0) o[0]++; }
  for (const v in todayZ) if (todayZ[v][0] / todayZ[v][1] >= .5) (B.hot[v] || (B.hot[v] = [])).push(0);
  for (const v in B.hot) { const h = B.hot[v].sort((a, b) => a - b), ch = h.filter((x, k) => k === 0 || x - h[k - 1] > 20); LAST[v] = ch[ch.length - 1]; }   // モーターの入れ替えの日（今日からの日数、0以下）
  const cb = (c, reg) => { const k = c + '|' + reg; return CB[k] || (CB[k] = { n: 0, p1: 0, p2: 0, p3: 0, sasa: 0, mak: 0, mksa: 0, nuk: 0, mkA: 0, nige: 0, sashi: 0, mkw: 0, mksw: 0, ns: 0, st: 0, top: 0, late: 0, L: 0, l2: 0 }); };
  for (let i = DAYS; i >= 1; i--) {
    const D = B.T[i]; if (!D) continue;
    for (const a of D.R) {
      for (let j = 0; j < 6; j++) { const o = 4 + 7 * j; if (a[o] > 0 && a[o + 1] === 1 && a[o + 2] >= 1 && a[o + 2] <= 6) { const z = RC[a[o]] || (RC[a[o]] = [0, 0]); z[0]++; if (a[o + 2] === 1) z[1]++; } }
      const v = a[0], wc = a[2], t = a[3]; if (wc === 0 || !(t > 0)) continue;
      const b = []; for (let j = 0; j < 6; j++) { const o = 4 + 7 * j; b.push({ reg: a[o], crs: a[o + 1], p: a[o + 2], st: Math.fround(a[o + 3]), er: a[o + 4], cls: a[o + 5], mn: a[o + 6] }); }
      let f1 = Infinity; for (const x of b) if (x.st < f1) f1 = x.st;
      const cnt = {}; for (const x of b) if (x.crs > 0) cnt[x.crs] = (cnt[x.crs] || 0) + 1;
      for (const x of b) {
        if (!(x.reg > 0) || isNaN(x.crs)) continue;
        if (cnt[x.crs] === 1) {
          const o = cb(x.crs, x.reg), c = x.crs, fp = !isNaN(x.p); o.n++;
          if (x.p === 1) o.p1++; if (x.p === 2) o.p2++; if (x.p <= 3) o.p3++;
          if (c === 1) { if (wc === 1) o.nige++; if (wc === 2 && t === 2) o.sasa++; if (wc >= 2 && t === 3) o.mak++; if (wc >= 3 && t === 4) o.mksa++; if (wc >= 2 && t === 5) o.nuk++; if (wc >= 2 && (t === 3 || t === 4)) o.mkA++; }
          if (wc === c) { if (t === 2) o.sashi++; if (t === 3) o.mkw++; if (t === 4) o.mksw++; }
          if (!isNaN(x.st)) { o.ns++; o.st += x.st; if (x.st <= f1 + 1e-6) o.top++; if (x.st >= .20) o.late++; }
          if (fp && x.p !== 1) { o.L++; if (x.p === 2) o.l2++; }
        }
        const q = AB[x.reg] || (AB[x.reg] = { ne: 0, e: 0, nw: 0, w: 0, ns: 0, s: 0, s2: 0 });
        if (!isNaN(x.er)) { q.ne++; q.e += x.er; if (x.p <= 6) { q.nw++; q.w += x.p - x.er; } }
        if (!isNaN(x.st)) { q.ns++; q.s += x.st; q.s2 += x.st * x.st; }
        if (i <= MDAYS && x.mn >= 0 && !isNaN(x.p) && x.cls > 0 && (LAST[v] === undefined || -i >= LAST[v])) {
          const m = MB[v + '|' + x.mn] || (MB[v + '|' + x.mn] = { n: 0, r: 0, ne: 0, e: 0 }); m.n++; m.r += (x.p <= 2 ? 1 : 0) - C['モーターE'][x.crs][x.cls]; if (!isNaN(x.er)) { m.ne++; m.e += x.er - C['モーターEr'][x.crs][x.cls]; }
        }
      }
    }
  }
  const FLD = { '1着': 'p1', '2着': 'p2', '3着内': 'p3', '差され': 'sasa', 'まくられ': 'mak', 'まくり差され': 'mksa', '抜かれ': 'nuk', '差し勝ち': 'sashi', 'まくり勝ち': 'mkw', 'まくり差し勝ち': 'mksw' }, f32 = Math.fround;
  function val(key, r) {                                          // 学習と同じ式
    if (key[0] !== '隠') {                                         // 2-1 の4つ（sasare_feat.py）
      const lane = key === '差し率' ? 2 : 1, o = CB[lane + '|' + num(((r.racers || {})[lane] || {}).number)], n = o ? o.n : 0, s = !o ? 0 : key === '差され率' ? o.sasa : key === 'まくられ率' ? o.mkA : key === '逃げ率' ? o.nige : o.sashi;
      return f32((s + K * C['二一_' + key]) / (n + K));
    }
    const [l, nm] = key.slice(2).split(/_(.*)/), lane = Number(l), p = (r.racers || {})[lane] || {}, reg = num(p.number);
    if (nm === 'モーター実力' || nm === 'モーター展示') { const m = MB[r.stadium_number + '|' + num(p.motor_number)]; return !m ? 0 : f32(nm === 'モーター実力' ? m.r / (m.n + MK) : m.e / (m.ne + MK)); }
    const q = AB[reg] || { ne: 0, e: 0, nw: 0, w: 0, ns: 0, s: 0, s2: 0 };
    if (nm === '展示いつもより') return (q.e + K * C['全_展示順位']) / (q.ne + K);      // いつもの展示順位（今日の順位から引く。丸めない）
    if (nm === '展示の割に走る') return f32((q.w + K * C['全_展示の割']) / (q.nw + K));
    if (nm === 'ST散らばり') { const mu = q.s / Math.max(q.ns, 1); return f32(Math.sqrt((Math.max(q.s2 - q.ns * mu * mu, 0) + K * C['全_ST散らばり_分散']) / (q.ns + K))); }
    const o = CB[lane + '|' + reg] || {}, k0 = C[lane + '_' + nm];
    if (nm === 'コースST') return f32(((o.st || 0) + K * k0) / ((o.ns || 0) + K));
    if (nm === 'トップST') return f32(((o.top || 0) + K * k0) / ((o.ns || 0) + K));
    if (nm === '出遅れ') return f32(((o.late || 0) + K * k0) / ((o.ns || 0) + K));
    if (nm === '負けて2着') return f32(((o.l2 || 0) + K * k0) / ((o.L || 0) + K));
    return f32(((o[FLD[nm]] || 0) + K * k0) / ((o.n || 0) + K));
  }
  const lane = KEYS.map(k => k[0] === '隠' ? Number(k.slice(2).split('_')[0]) : (k === '差し率' ? 2 : 1)), kind = KEYS.map(k => k[0] !== '隠' ? 'c' : /展示いつもより$/.test(k) ? 'e' : /(展示|モーター|ST散らばり|内へ動く)/.test(k) ? 'a' : 'c'), R = {};
  for (const r of races(J)) R[r.stadium_number + '-' + r.race_number] = { g: [1, 2, 3, 4, 5, 6].map(b => num(((r.racers || {})[b] || {}).number) || 0), x: KEYS.map((k, i) => { const y = val(k, r); return Number(kind[i] === 'e' ? y.toPrecision(15) : y.toPrecision(9)); }) };
  const out = { day: `${day.slice(0, 4)}-${day.slice(4, 6)}-${day.slice(6, 8)}`, days: Object.keys(B.T).length, keys: KEYS, lane, kind, R };
  const NG = {}, pc = x => Math.round(x * 100) + '%', lo = x => Math.floor(x * 100) + '%';   // lo＝「未満」の線のしるしは切り捨て（34.8% を 35% と書かない）
                // 見送りのしるし（s＝[その艇, 書く文]。艇が0なら選手によらない）
  for (const r of races(J)) {
    const P = r.racers || {}, q = P[1] || {}, sub = String(r.subtitle || ''), age = num(q.age), w = Math.fround(num(q.weight)), z = RC[num(q.number)] || [0, 0], s = [];
    const late = val('隠_1_出遅れ', r), sec = val('隠_2_2着', r), mak = val('隠_4_まくり勝ち', r);
    if (/優勝戦/.test(sub) && !/準/.test(sub)) s.push([0, '優勝戦']);
    if (age >= NGT.age) s.push([1, `1号艇${age}歳`]);
    if (w >= NGT.wt) s.push([1, `1号艇${num(q.weight)}kg`]);
    if (z[0] >= NGT.n1 && Math.fround(z[1] / z[0]) < NGT.w1) s.push([1, `1号艇の1コース1着${lo(z[1] / z[0])}`]);
    if (late >= NGT.late) s.push([1, `1号艇の出遅れ${pc(late)}`]);
    if (sec < NGT.second) s.push([2, `2号艇の2着残り${lo(sec)}`]);
    if (mak >= NGT.makuri) s.push([4, `4号艇のまくり勝ち${pc(mak)}`]);
    if (s.length) NG[r.stadium_number + '-' + r.race_number] = { g: R[r.stadium_number + '-' + r.race_number].g, s };
  }
  Object.defineProperty(out, 'ng', { value: { day: out.day, days: out.days, R: NG }, enumerable: false });   // hid_today.json には入れない（別のファイル）
  return out;
}
function ngRows(ymd, J, NG) {                                      // 見送りの一覧の結果（1レース1行）。1-2・1=2＝100円あたりの払戻÷100（外れ0・1か2号艇の返還は「返還」）
  const out = [];
  for (const r of races(J)) {
    const X = r.result || {}, Y = X.payouts || {}, e = NG.R[r.stadium_number + '-' + r.race_number] || { s: [] }, yu = e.s.some(x => x[1] === '優勝戦') ? 1 : 0, n = e.s.length; if (!(Y.exacta || []).length) continue;
    const rf = (X.refunds || []).some(b => b === 1 || b === 2), pay = (k, c) => rf ? '返還' : (Y[k] || []).filter(p => String(p.combination) === c).reduce((a, p) => a + Number(p.amount), 0) / 100;
    out.push([ymd, r.stadium_number, r.race_number, String(r.closed_at || '').slice(11, 16), n, yu, n >= 2 || yu ? 1 : 0, pay('exacta', '1-2'), pay('quinella', '1=2')].join(','));
  }
  return out;
}
// 1レースの材料（通知・記録にも同じ式を写す）：F に足す { 名前: 値 }。選手が朝の出走表と変わった艇の率は使わない
function apply(race, T) {
  const e = ((T || {}).R || {})[race.stadium_number + '-' + race.race_number], out = {}; if (!e) return out;
  const P = ((race.preview || {}).racers) || {}, B = race.racers || {}, er = ranks([1, 2, 3, 4, 5, 6].map(b => Math.fround(num((P[b] || {}).exhibition_time))));
  T.keys.forEach((k, i) => { const b = T.lane[i], x = e.x[i]; let y = NaN; if (num((B[b] || {}).number) === e.g[b - 1]) { if (T.kind[i] === 'a') y = x; else if (T.kind[i] === 'e') y = er[b - 1] - x; else if (num((P[b] || {}).course_number) === b) y = x; } out[k] = Math.fround(y); });
  return out;
}
async function getJSON(url) { for (let i = 0; i < 3; i++) { try { const r = await fetch(url, { headers: { 'User-Agent': UA }, signal: AbortSignal.timeout(60e3) }); if (r.status === 404) return null; if (r.ok) return await r.json(); } catch (e) { /* もう一度 */ } await new Promise(s => setTimeout(s, 3000)); } return null; }
async function load(d) { const L = process.env.Q12_LOCAL_DIR ? path.join(process.env.Q12_LOCAL_DIR, d + '.json') : null; return L ? (fs.existsSync(L) ? JSON.parse(fs.readFileSync(L, 'utf8')) : null) : getJSON(`${V1}${d.slice(0, 4)}/${d}.json`); }
module.exports = { extract, makeToday, apply, ranks, addDays8, ngRows };
if (require.main === module) (async () => {
  const cmd = process.argv[2] || 'fill', day = process.argv[3] || today8();
  if (cmd === 'fill') for (let i = 20; i >= 1; i--) { const d = addDays8(day, -i), f = path.join(RD, d + '.csv'); if (fs.existsSync(f)) continue; const J = await load(d); if (!J) { console.log(d, '読めない'); continue; } const E = extract(J); if (E.n < 20) { console.log(d, '結果が少ないので足さない', E.n); continue; } fs.mkdirSync(RD, { recursive: true }); fs.writeFileSync(f, E.text); console.log('足した', d, E.n); }
  const J = await load(day); if (!J) { console.log('今日の出走表が読めない'); process.exit(1); }
  const T = makeToday(day, J); fs.writeFileSync(path.join(DIR, 'hid_today.json'), JSON.stringify(T)); fs.writeFileSync(path.join(DIR, 'ng_today.json'), JSON.stringify(T.ng)); console.log('今日の表', T.day, '日数', T.days, 'レース', Object.keys(T.R).length, '率', T.keys.length);
  const L = Object.values(T.ng.R); console.log('1-2の見送りの表', T.ng.day, 'しるし2つ以上か優勝戦', L.filter(x => x.s.length >= 2 || x.s.some(y => y[1] === '優勝戦')).length, 'あと1つ', L.filter(x => x.s.length === 1 && x.s[0][1] !== '優勝戦').length);
  const from = (process.env.Q12_NG_FROM || '').replace(/-/g, '');
  let OWN = null, OM = null; if (fs.existsSync(path.join(__dirname, 'own.js'))) try { OWN = require('./own.js'); OM = OWN.models(DIR); } catch (e) { console.log('自分で買うなら：' + e); }   // 朝のメールの「自分で1=2を買うなら」（own.js）。own.js かモデルが無ければ何もしない
  if (OM && from && day >= from) try { const S = OWN.score(J, T, OM); fs.writeFileSync(path.join(DIR, 'own_today.json'), JSON.stringify(S)); console.log('自分で買うなら', S.day, 'レース', Object.keys(S.R).length, '一覧', OWN.pick(J, S, T.ng).length); } catch (e) { console.log('自分で買うなら：' + e); }
  if (cmd === 'fill' && from) for (let i = 20; i >= 1; i--) {      // 前の日までの一覧の結果を足す
    const d = addDays8(day, -i), f = path.join(DIR, `ng_${d.slice(0, 4)}.csv`); if (d < from || (fs.existsSync(f) && fs.readFileSync(f, 'utf8').includes('\n' + d + ','))) continue;
    const Q = await load(d); if (!Q || extract(Q).n < 20) { console.log('見送りの結果', d, 'まだ'); continue; }
    const TD = makeToday(d, Q), rows = ngRows(d, Q, TD.ng); if (!fs.existsSync(f)) fs.writeFileSync(f, '日付,場,R,締切,しるし,優勝戦,見送り,1-2,1=2\n'); fs.appendFileSync(f, rows.map(x => x + '\n').join('')); console.log('見送りの結果', d, rows.length);
    if (OM) try { const g = path.join(DIR, `own_${d.slice(0, 4)}.csv`), L = OWN.rows(d, Q, OWN.score(Q, TD, OM), TD.ng); if (!fs.existsSync(g)) fs.writeFileSync(g, OWN.HEAD + '\n'); fs.appendFileSync(g, L.map(x => x + '\n').join('')); console.log('自分で買うならの結果', d, L.length); } catch (e) { console.log('自分で買うならの結果：' + e); }
  }
})();
