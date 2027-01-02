// own.js（2026-12-28、版18）：朝のメールの「自分で1=2を買うなら」の一覧。来る確率25%以上の中で、来る割に配当が安くなりにくい順（値＝2連複1=2の払戻の見込み）の上位15レース
//   毎朝 Actions（node q12/hid.js fill）で、今日の全レースの確率 p と値 o を出して own_today.json に書く。通知（GAS）はそれを読むだけ
//   材料は朝に分かるものだけ：出走表の94項目＋出走表に無い率46種（「展示いつもより」は今日の展示の順位が要るので使わない。コースの率は枠なりとみなす）。選手が表と変わった艇の率は使わない
//   確かめ（毎年作り直し・2021〜2026年、morning_ev.py・morning_ev_rest.py・own27.py。線は数える前に書いた）：★★の通知を除いた残りを毎日全部買うと、的中35〜36%・回収 94.8%（2021〜23）・93.7%（2024〜26）。前の「1=2が来そう」15は 45%前後・86.6%・84.5%
//   own_today.json：{ day, made, name, R: { '場-R': { g: [1〜6号艇の登録番号], p: 来る確率, o: 値 } } }。前の日までの一覧の結果は own_年.csv（日付,場,R,締切,順,確率,値,1=2）。1=2＝100円あたりの払戻÷100（外れ0、1か2号艇の返還は「返還」）
'use strict';
const fs = require('fs'), path = require('path'), Q12 = require('./q12core.js');
const FILES = { v: 'model_2027_ownv.json', p: 'model_2027_ownp.json' }, MIN = 0.25, N = 15, FROM = '10:00', TO = '20:50';
const races = J => Object.values(((J || {}).programs || {}).stadiums || {}).flatMap(S => Object.values(S.races || {})), id = r => r.stadium_number + '-' + r.race_number, hm = r => String(r.closed_at || '').slice(11, 16);
function models(dir) { const M = {}; for (const k in FILES) { const f = path.join(dir, FILES[k]); if (!fs.existsSync(f)) return null; M[k] = JSON.parse(fs.readFileSync(f, 'utf8')); } return M; }   // どちらか無ければ null（一覧を使わない）
function feats(r, T) {                       // 1レースの材料（展示の前の形）
  const e = T.R[id(r)]; if (!e) return null;
  const ro = Object.assign({}, r); delete ro.preview; const F = Q12.features(ro).F, B = r.racers || {};
  T.keys.forEach((k, i) => { if (T.kind[i] === 'e') return; const b = T.lane[i]; F[k[0] === '隠' ? k : '二一_' + k] = Number((B[b] || {}).number) === e.g[b - 1] ? Math.fround(e.x[i]) : NaN; });
  return F;
}
function score(J, T, M) {
  const R = {};
  for (const r of races(J)) {
    const F = feats(r, T); if (!F) continue; const p = Q12.hitProb(M.p, F), xs = M.v.cols.map(c => F[c] === undefined ? NaN : Math.fround(F[c]));
    let o = 0; for (const m of M.v.models) o += Q12.predictOne(m, xs) / m.thr[0]; o /= M.v.models.length; if (!(p >= 0) || !(o >= 0)) continue;
    R[id(r)] = { g: T.R[id(r)].g, p: Number(p.toFixed(6)), o: Number(o.toFixed(6)) };
  }
  return { day: T.day, made: new Date(Date.now() + 9 * 3600e3).toISOString().slice(0, 16).replace('T', ' '), name: M.v.name, R };
}
const skip = (NG, k) => { const s = ((NG.R || {})[k] || {}).s || []; return s.length >= 2 || s.some(x => x[1] === '優勝戦'); };   // 「1-2を見送るレース」（しるし2つ以上か優勝戦）は入れない
function pick(J, S, NG) { return races(J).filter(r => hm(r) >= FROM && hm(r) <= TO && S.R[id(r)] && S.R[id(r)].p >= MIN && !skip(NG, id(r))).sort((a, b) => S.R[id(b)].o - S.R[id(a)].o).slice(0, N); }
function rows(ymd, J, S, NG) {               // 一覧の結果（結果の出たレースだけ）
  const out = [];
  pick(J, S, NG).forEach((r, i) => {
    const X = r.result || {}, q = (X.payouts || {}).quinella || []; if (!q.length) return;
    const y = (X.refunds || []).some(b => b === 1 || b === 2) ? '返還' : q.filter(p => String(p.combination) === '1=2').reduce((a, p) => a + Number(p.amount), 0) / 100, e = S.R[id(r)];
    out.push([ymd, r.stadium_number, r.race_number, hm(r), i + 1, e.p.toFixed(4), e.o.toFixed(4), y].join(','));
  });
  return out;
}
module.exports = { FILES, models, feats, score, pick, rows, HEAD: '日付,場,R,締切,順,確率,値,1=2' };
