"""Self-contained HTML view of an alignment, coloured by embedding consistency."""
from __future__ import annotations

import base64
import html
import json
from typing import Sequence

import numpy as np

# Upper edges of the colour bins (cosine); the last bin is open-ended.
BINS = [0.1, 0.2, 0.35, 0.5, 0.65]


def _round(a: np.ndarray):
    return [None if np.isnan(v) else round(float(v), 3) for v in a]


def _b64(a) -> str | None:
    return None if a is None else base64.b64encode(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).decode()


def alignment_html(names: Sequence[str], rows: Sequence[str], residue: np.ndarray, column: np.ndarray,
                   count: np.ndarray, title: str = "vcmsa2 alignment", detail: dict | None = None) -> str:
    """`detail` is the dict from `consistency.column_detail`; it feeds the column inspector."""
    data = {
        "names": list(names),
        "rows": list(rows),
        "residue": [_round(r) for r in residue],
        "column": _round(column),
        "count": [int(c) for c in count],
        "bins": BINS,
    }
    if detail is not None:
        data["alt"] = {"col": [[None if c < 0 else int(c) for c in r] for r in detail["alt_col"]],
                       "score": [_round(r) for r in detail["alt_score"]]}
        data["profile"] = _b64(detail["profile"])
        data["pair"] = _b64(detail["pair"])
    return (_TEMPLATE.replace("__TITLE__", html.escape(title))
            .replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))


_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  --surface: #fcfcfa; --ink: #1a1a19; --muted: #6b6a64; --rule: #e4e3de; --gap: #f1f0ec;
  --b0: #cde2fb; --b1: #9ec5f4; --b2: #6da7ec; --b3: #3987e5; --b4: #256abf; --b5: #104281;
  --t0: #1a1a19; --t1: #1a1a19; --t2: #1a1a19; --t3: #ffffff; --t4: #ffffff; --t5: #ffffff;
  --flag: #c2410c; --panel: #f6f5f1;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --surface: #1a1a19; --ink: #f0efec; --muted: #a3a29a; --rule: #34332f; --gap: #242422;
    --b0: #0d366b; --b1: #184f95; --b2: #256abf; --b3: #3987e5; --b4: #6da7ec; --b5: #b7d3f6;
    --t0: #f0efec; --t1: #f0efec; --t2: #ffffff; --t3: #ffffff; --t4: #1a1a19; --t5: #1a1a19;
    --flag: #fb923c; --panel: #222220;
  }
}
* { box-sizing: border-box; }
body { margin: 0; padding: 20px 16px; background: var(--surface); color: var(--ink);
       font: 14px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif; }
h1 { font-size: 18px; margin: 0 0 2px; font-weight: 600; }
.sub { color: var(--muted); margin: 0 0 14px; }
.controls { display: flex; flex-wrap: wrap; gap: 16px; align-items: center; margin-bottom: 12px; }
.controls label { cursor: pointer; }
.legend { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; color: var(--muted); font-size: 12px; }
.sw { display: inline-block; width: 14px; height: 14px; border-radius: 3px; vertical-align: -3px; margin-right: 4px; }
.scroll { overflow-x: auto; border: 1px solid var(--rule); border-radius: 6px; }
.grid { display: grid; grid-template-columns: auto 1fr; font: 12px/16px ui-monospace, Menlo, Consolas, monospace; }
.names { position: sticky; left: 0; background: var(--surface); z-index: 1; border-right: 1px solid var(--rule); }
.names div { padding: 0 8px; height: 16px; white-space: nowrap; }
.names .track, .seqs .track { height: 44px; }
.names .ruler, .seqs .ruler { height: 16px; }
.names .track { display: flex; align-items: flex-end; color: var(--muted); font: 11px system-ui, sans-serif; padding-bottom: 2px; }
.seqs { padding-right: 8px; }
.row { display: flex; height: 16px; }
.row span { width: 11px; text-align: center; flex: none; }
.ruler span { color: var(--muted); font-size: 10px; text-align: left; overflow: visible; white-space: nowrap; }
.track { display: flex; align-items: flex-end; }
.track span { width: 11px; flex: none; display: flex; align-items: flex-end; justify-content: center; height: 100%; }
.track i { display: block; width: 9px; border-radius: 2px 2px 0 0; }
.cell.gap { color: var(--muted); }
.seqs { cursor: pointer; }
.hl { outline: 1px solid var(--ink); outline-offset: -1px; }
.pin { box-shadow: inset 1px 0 0 var(--ink), inset -1px 0 0 var(--ink); }
.flag .misfit { box-shadow: inset 0 -3px 0 var(--flag); }
.flag .misfit.pin { box-shadow: inset 1px 0 0 var(--ink), inset -1px 0 0 var(--ink), inset 0 -3px 0 var(--flag); }
.cell.sel { outline: 2px solid var(--ink); outline-offset: -2px; font-weight: 700; }
.ptrack span.own i { outline: 1px solid var(--ink); }
.swf { display: inline-block; width: 14px; height: 14px; vertical-align: -3px; margin-right: 4px;
       box-shadow: inset 0 -3px 0 var(--flag); border: 1px solid var(--rule); }
#hint { color: var(--muted); margin: 12px 0 0; }
#insp { margin-top: 14px; border: 1px solid var(--rule); border-radius: 6px; background: var(--panel); padding: 12px 14px; }
.ihead { display: flex; flex-wrap: wrap; gap: 6px 16px; align-items: center; margin-bottom: 10px; }
.ihead h2 { font-size: 15px; margin: 0; font-weight: 600; min-width: 92px; text-align: center; }
.ihead .nav { display: flex; align-items: center; gap: 4px; }
.ihead .stats { color: var(--muted); }
.ihead .stats b { color: var(--ink); font-weight: 600; }
.ihead .right { margin-left: auto; display: flex; gap: 14px; align-items: center; }
button { font: inherit; color: var(--ink); background: var(--surface); border: 1px solid var(--rule);
         border-radius: 5px; padding: 2px 9px; cursor: pointer; }
button:hover { border-color: var(--muted); }
.ibody { display: flex; flex-wrap: wrap; gap: 20px; align-items: flex-start; }
.ilist { flex: 1 1 420px; min-width: 0; max-height: 460px; overflow: auto; border: 1px solid var(--rule);
         border-radius: 6px; background: var(--surface); }
.ilist table { border-collapse: collapse; width: 100%; font-size: 12px; }
.ilist th { position: sticky; top: 0; background: var(--surface); text-align: left; font-weight: 600;
            color: var(--muted); padding: 5px 8px; border-bottom: 1px solid var(--rule); white-space: nowrap; }
.ilist td { padding: 2px 8px; border-bottom: 1px solid var(--rule); white-space: nowrap; }
.ilist tr:last-child td { border-bottom: 0; }
.ilist tbody tr { cursor: pointer; }
.ilist tbody tr:hover, .ilist tbody tr.hov { background: var(--gap); }
.ilist tbody tr.sel td { background: var(--gap); font-weight: 600; }
.ilist td.res { font-family: ui-monospace, Menlo, Consolas, monospace; }
.ilist td.num { font-variant-numeric: tabular-nums; }
.bar { display: flex; align-items: center; gap: 6px; min-width: 150px; }
.bar > span { flex: 1; height: 10px; background: var(--gap); border-radius: 2px; overflow: hidden; }
.bar i { display: block; height: 100%; border-radius: 0 2px 2px 0; }
.bar b { width: 34px; text-align: right; font-weight: inherit; font-variant-numeric: tabular-nums; }
.alt a { color: inherit; }
.alt .up { color: var(--flag); font-weight: 700; }
.imat { flex: 0 0 auto; max-width: 100%; }
.imat canvas { display: block; max-width: 100%; cursor: crosshair; }
.imat p, .note { color: var(--muted); font-size: 12px; margin: 6px 0 0; max-width: 420px; }
#tip { position: fixed; pointer-events: none; background: var(--ink); color: var(--surface);
       padding: 6px 8px; border-radius: 6px; font-size: 12px; line-height: 1.45; display: none; z-index: 5;
       max-width: 280px; }
</style>
</head>
<body>
<h1>__TITLE__</h1>
<p class="sub" id="summary"></p>
<div class="controls">
  <span>Colour by:
    <label><input type="radio" name="mode" value="residue" checked> residue</label>
    <label><input type="radio" name="mode" value="column"> column</label>
  </span>
  <span>Scale:
    <label title="bins from this alignment's own score quantiles"><input type="radio" name="scale" value="relative" checked> relative</label>
    <label title="fixed cosine bins, comparable across alignments"><input type="radio" name="scale" value="absolute"> absolute</label>
  </span>
  <label id="flagctl" hidden><input type="checkbox" id="flag" checked> <span class="swf"></span>flag residues that score higher in another column</label>
  <div class="legend" id="legend"></div>
</div>
<div class="scroll"><div class="grid">
  <div class="names" id="names"></div>
  <div class="seqs" id="seqs"></div>
</div></div>
<p id="hint">Click a column to inspect it; click a residue to also see how well it fits every other column. &larr; / &rarr; step through columns, Esc closes.</p>
<section id="insp" hidden>
  <div class="ihead">
    <span class="nav"><button id="prev" aria-label="previous column">&lsaquo;</button><h2 id="ititle"></h2><button id="next" aria-label="next column">&rsaquo;</button></span>
    <span class="stats" id="istats"></span>
    <span class="right">
      <span>Order:
        <label><input type="radio" name="sort" value="aln" checked> alignment</label>
        <label><input type="radio" name="sort" value="score"> worst fit first</label>
      </span>
      <button id="close">Close</button>
    </span>
  </div>
  <div class="ibody">
    <div class="ilist"><table><thead id="ihead"></thead><tbody id="irows"></tbody></table></div>
    <div class="imat" id="imat"><canvas id="mat"></canvas><p id="matcap"></p></div>
  </div>
</section>
<div id="tip"></div>
<script>
const D = __DATA__;
const n = D.rows.length, L = D.rows[0].length;
let edgesNow = D.bins;
const bin = v => { if (v === null) return -1; let b = 0; while (b < edgesNow.length && v >= edgesNow[b]) b++; return b; };
const quantile = (a, q) => { const s = [...a].sort((x, y) => x - y); const i = (s.length - 1) * q;
  return s[Math.floor(i)] + (s[Math.ceil(i)] - s[Math.floor(i)]) * (i - Math.floor(i)); };
const fmt = v => v === null ? "n/a" : v.toFixed(2);

const esc = s => String(s).replace(/[<>&"]/g, c => ({"<": "&lt;", ">": "&gt;", "&": "&amp;", '"': "&quot;"}[c]));
const $ = id => document.getElementById(id);

// detail for the inspector (absent if the page was written without it, or the alignment is too large)
const unb64 = s => { if (typeof s !== "string") return null; const b = atob(s), a = new Uint8Array(b.length);
  for (let i = 0; i < b.length; i++) a[i] = b.charCodeAt(i); return a; };
const deq = q => q / 127.5 - 1;
const PAIR = unb64(D.pair), PROF = unb64(D.profile), ALT = D.alt || null;
const pairOff = []; { let o = 0; D.count.forEach((k, c) => { pairOff[c] = o; if (k >= 2) o += k * k; }); }
const misfit = (s, c) => ALT && ALT.score[s][c] !== null && D.residue[s][c] !== null && ALT.score[s][c] > D.residue[s][c];

const scored = D.column.filter(v => v !== null);
const mean = scored.reduce((a, b) => a + b, 0) / Math.max(scored.length, 1);

function legend() {
  const lo = [null, ...edgesNow];
  document.getElementById("legend").innerHTML = lo.map((a, b) => {
    const hi = edgesNow[b];
    const txt = a === null ? `< ${hi.toFixed(2)}` : hi === undefined ? `≥ ${a.toFixed(2)}` : `${a.toFixed(2)}–${hi.toFixed(2)}`;
    return `<span><span class="sw" style="background:var(--b${b})"></span>${txt}</span>`;
  }).join("") + `<span><span class="sw" style="background:var(--gap);border:1px solid var(--rule)"></span>unscored</span>`;
}

// residue position (1-based) of each cell
const resPos = D.rows.map(r => { let k = 0; return [...r].map(ch => "-.".includes(ch) ? null : ++k); });

const names = document.getElementById("names"), seqs = document.getElementById("seqs");
const resOff = []; { let o = 0; resPos.forEach((r, s) => { resOff[s] = o; o += r.filter(x => x !== null).length; }); }
let nMisfit = 0;
if (ALT) for (let s = 0; s < n; s++) for (let c = 0; c < L; c++) if (misfit(s, c)) nMisfit++;
$("summary").textContent = `${n} sequences · ${L} columns · mean column cosine ${mean.toFixed(2)}` +
  (ALT ? ` · ${nMisfit} residue${nMisfit === 1 ? "" : "s"} scoring higher in another column` : "");
$("flagctl").hidden = !ALT;

names.innerHTML = `<div class="track">column score</div><div class="track" id="plabel" hidden></div><div class="ruler"></div>` +
  D.names.map(s => `<div>${esc(s)}</div>`).join("");
const plabel = $("plabel");

const track = document.createElement("div"); track.className = "track";
track.innerHTML = D.column.map((v, c) => `<span data-c="${c}">${v === null ? "" : "<i></i>"}</span>`).join("");
const ruler = document.createElement("div"); ruler.className = "row ruler";
ruler.innerHTML = Array.from({length: L}, (_, c) => `<span>${(c + 1) % 10 === 0 ? c + 1 : ""}</span>`).join("");
const ptrack = document.createElement("div"); ptrack.className = "track ptrack"; ptrack.hidden = true;
ptrack.innerHTML = Array.from({length: L}, (_, c) => `<span data-c="${c}" data-p="1"><i></i></span>`).join("");
seqs.append(track, ptrack, ruler);
const rowEls = D.rows.map((r, s) => {
  const el = document.createElement("div"); el.className = "row";
  el.innerHTML = [...r].map((ch, c) => `<span class="cell${misfit(s, c) ? " misfit" : ""}" data-s="${s}" data-c="${c}">${ch}</span>`).join("");
  seqs.append(el); return el;
});

const state = {mode: "residue", scale: "relative", pin: null, sel: null, sort: "aln", hov: null};
const colEls = c => [track.children[c], ptrack.children[c], ruler.children[c], ...rowEls.map(el => el.children[c])];
function paint() {
  const vals = state.mode === "residue" ? D.residue.flat() : D.column;
  const v = vals.filter(x => x !== null);
  if (state.scale === "absolute" || v.length < 6) {
    edgesNow = D.bins;
  } else {
    edgesNow = [1, 2, 3, 4, 5].map(k => quantile(v, k / 6));
    for (let k = 1; k < edgesNow.length; k++) edgesNow[k] = Math.max(edgesNow[k], edgesNow[k - 1] + 1e-3);
  }
  legend();
  // column track: absolute height on [0, 1], relative height on [min, max] of the column scores
  const cv = D.column.filter(x => x !== null);
  const lo = state.scale === "absolute" ? 0 : Math.min(...cv), hi = state.scale === "absolute" ? 1 : Math.max(...cv);
  [...track.children].forEach((sp, c) => {
    const val = D.column[c]; if (val === null) return;
    const h = Math.max(0, Math.min(1, (val - lo) / Math.max(hi - lo, 1e-6)));
    sp.firstChild.style.height = Math.max(3, h * 40) + "px";
    sp.firstChild.style.background = `var(--b${bin(val)})`;
  });
  rowEls.forEach((el, s) => [...el.children].forEach((cell, c) => {
    const gap = resPos[s][c] === null;
    const x = gap ? null : (state.mode === "residue" ? D.residue[s][c] : D.column[c]);
    const b = bin(x);
    cell.classList.toggle("gap", gap);
    cell.style.background = gap ? "" : b < 0 ? "var(--gap)" : `var(--b${b})`;
    cell.style.color = gap || b < 0 ? "" : `var(--t${b})`;
  }));
  inspect();
}

// ---- column inspector ----
const members = c => { const m = []; for (let s = 0; s < n; s++) if (resPos[s][c] !== null) m.push(s); return m; };
const allRes = D.residue.flat().filter(x => x !== null);
const resMax = allRes.length ? Math.max(...allRes) : 1;
const barW = v => { const hi = state.scale === "absolute" ? 1 : Math.max(resMax, 1e-6);
  return v === null ? 0 : Math.max(0, Math.min(1, v / hi)) * 100; };
// mean cosine of residue (s, c0) to the residues of every column
function profile(s, c0) {
  if (!PROF) return null;
  const o = (resOff[s] + resPos[s][c0] - 1) * L;
  return Array.from({length: L}, (_, c) => c === c0 ? D.residue[s][c0] : D.count[c] ? deq(PROF[o + c]) : null);
}
let order = [];   // rows of the inspector: {s, i (index among the column's members), v}

function setPin(c, s = null) {
  if (state.pin !== null) colEls(state.pin).forEach(e => e.classList.remove("pin", "sel"));
  state.pin = c; state.sel = c !== null && s !== null && resPos[s][c] !== null ? s : null; state.hov = null;
  if (c !== null) {
    colEls(c).forEach(e => e.classList.add("pin"));
    if (state.sel !== null) rowEls[state.sel].children[c].classList.add("sel");
    const sc = document.querySelector(".scroll"), x = track.children[c].offsetLeft, w = names.offsetWidth;
    if (x - sc.scrollLeft < w + 22) sc.scrollLeft = x - w - 22;
    else if (x - sc.scrollLeft > sc.clientWidth - 33) sc.scrollLeft = x - sc.clientWidth + 33;
  }
  inspect();
}

function inspect() {
  const c = state.pin;
  $("insp").hidden = c === null; $("hint").hidden = c !== null;
  const showP = c !== null && state.sel !== null && !!PROF;
  ptrack.hidden = plabel.hidden = !showP;
  if (c === null) return;
  const mem = members(c), k = mem.length;
  order = mem.map((s, i) => ({s, i, v: D.residue[s][c]}));
  if (state.sort === "score") order.sort((a, b) => (a.v ?? 2) - (b.v ?? 2));

  $("ititle").textContent = `Column ${c + 1}`;
  const comp = {}; mem.forEach(s => { const ch = D.rows[s][c]; comp[ch] = (comp[ch] || 0) + 1; });
  const compTxt = Object.entries(comp).sort((a, b) => b[1] - a[1]).map(([ch, m]) => `${ch}×${m}`).join(" ");
  const vs = order.map(o => o.v).filter(v => v !== null);
  const nm = mem.filter(s => misfit(s, c)).length;
  $("istats").innerHTML = `<b>${k}</b>/${n} residues · mean cosine <b>${fmt(D.column[c])}</b>` +
    (vs.length ? ` · residue range <b>${fmt(Math.min(...vs))}</b>–<b>${fmt(Math.max(...vs))}</b>` : "") +
    (ALT && nm ? ` · <b>${nm}</b> scoring higher elsewhere` : "") + ` · ${esc(compTxt) || "empty"}` + (k < n ? ` gap×${n - k}` : "");

  $("ihead").innerHTML = `<tr><th>Sequence</th><th>Residue</th><th>Mean cosine to rest of column</th>` +
    (ALT ? `<th>Best other column</th>` : "") + `</tr>`;
  $("irows").innerHTML = order.map(({s, v}) => {
    const b = bin(v);
    let alt = "";
    if (ALT) {
      const ac = ALT.col[s][c], as = ALT.score[s][c];
      alt = `<td class="alt num">` + (ac === null ? "–" :
        `<a href="#" data-goto="${ac}" data-s="${s}">col ${ac + 1}</a> · ${fmt(as)}` +
        (misfit(s, c) ? ` <span class="up" title="scores higher there than in this column">▲ higher</span>` : "")) + `</td>`;
    }
    return `<tr data-s="${s}" class="${state.sel === s ? "sel" : ""}"><td>${esc(D.names[s])}</td>` +
      `<td class="res">${D.rows[s][c]}${resPos[s][c]}</td>` +
      `<td><div class="bar"><span><i style="width:${barW(v)}%;background:${b < 0 ? "transparent" : `var(--b${b})`}"></i></span><b>${fmt(v)}</b></div></td>${alt}</tr>`;
  }).join("") || `<tr><td colspan="4">No residues in this column.</td></tr>`;

  // profile of the selected residue, drawn as a track aligned with the alignment columns
  if (showP) {
    const s = state.sel, pr = profile(s, c), pv = pr.filter(x => x !== null);
    const hi = state.scale === "absolute" ? 1 : Math.max(...pv, 1e-6);
    plabel.textContent = `${D.names[s]} ${D.rows[s][c]}${resPos[s][c]} vs. each column`;
    plabel.title = "mean cosine of the selected residue to the residues of every column";
    [...ptrack.children].forEach((sp, j) => {
      const v = pr[j], i = sp.firstChild;
      sp.classList.toggle("own", j === c);
      i.style.display = v === null ? "none" : "";
      if (v === null) return;
      i.style.height = Math.max(2, Math.max(0, Math.min(1, v / hi)) * 40) + "px";
      i.style.background = `var(--b${bin(v)})`;
    });
  }
  drawMat();
}

// pairwise cosine matrix of the pinned column, rows/columns in the same order as the table
let matGeo = null;
function drawMat() {
  const c = state.pin, cv = $("mat"), cap = $("matcap");
  matGeo = null;
  if (c === null) return;
  const k = order.length;
  if (!PAIR || k < 2) {
    cv.style.display = "none";
    cap.textContent = k < 2 ? "A pairwise matrix needs at least two residues in the column."
      : ALT ? "Pairwise matrices were left out of this page (alignment larger than --html-detail-max)."
      : "This page was written without per-column detail.";
    return;
  }
  cv.style.display = "";
  const cs = Math.max(1, Math.min(22, Math.floor(380 / k))), m = cs >= 11 ? 14 : 0, size = m + cs * k;
  const dpr = window.devicePixelRatio || 1, css = getComputedStyle(document.documentElement);
  const col = v => css.getPropertyValue(v).trim();
  cv.width = size * dpr; cv.height = size * dpr; cv.style.width = size + "px"; cv.style.height = size + "px";
  const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, size, size);
  const fills = [0, 1, 2, 3, 4, 5].map(b => col(`--b${b}`)), gapc = col("--gap"), ink = col("--ink"), muted = col("--muted");
  const pad = cs >= 6 ? 1 : 0, off = pairOff[c];
  for (let a = 0; a < k; a++) for (let b = 0; b < k; b++) {
    g.fillStyle = a === b ? gapc : fills[bin(deq(PAIR[off + order[a].i * k + order[b].i]))];
    g.fillRect(m + b * cs, m + a * cs, cs - pad, cs - pad);
  }
  if (m) {
    g.font = "10px ui-monospace, Menlo, Consolas, monospace"; g.textAlign = "center"; g.textBaseline = "middle";
    order.forEach(({s}, a) => {
      g.fillStyle = s === state.sel || s === state.hov ? ink : muted;
      g.fillText(D.rows[s][c], m + a * cs + (cs - pad) / 2, m / 2 - 1);
      g.fillText(D.rows[s][c], m / 2 - 1, m + a * cs + (cs - pad) / 2);
    });
  }
  g.strokeStyle = ink;
  [[state.sel, 2], [state.hov, 1]].forEach(([s, w]) => {
    const a = order.findIndex(o => o.s === s); if (a < 0) return;
    g.lineWidth = w; const h = w / 2;
    g.strokeRect(m + h, m + a * cs + h, cs * k - pad - w, cs - pad - w);
    g.strokeRect(m + a * cs + h, m + h, cs - pad - w, cs * k - pad - w);
  });
  matGeo = {cs, m, k, off};
  cap.textContent = `Pairwise cosine between the ${k} residues of column ${c + 1}, in the table's order and the same colour bins as the alignment. Hover for values; click to select a residue.`;
}
function matAt(e) {
  if (!matGeo) return null;
  const r = $("mat").getBoundingClientRect(), {cs, m, k} = matGeo, sc = r.width / (m + cs * k);
  const b = Math.floor(((e.clientX - r.left) / sc - m) / cs), a = Math.floor(((e.clientY - r.top) / sc - m) / cs);
  return a >= 0 && b >= 0 && a < k && b < k ? [a, b] : null;
}
function placeTip(e, html) {
  tip.innerHTML = html; tip.style.display = "block";
  tip.style.left = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
  tip.style.top = Math.min(e.clientY + 16, innerHeight - tip.offsetHeight - 8) + "px";
}
function setHov(s) {
  if (state.hov === s) return;
  state.hov = s;
  [...$("irows").children].forEach(tr => tr.classList.toggle("hov", s !== null && +tr.dataset.s === s));
  drawMat();
}
document.querySelectorAll("input[name=mode]").forEach(r => r.addEventListener("change", e => { state.mode = e.target.value; paint(); }));
document.querySelectorAll("input[name=scale]").forEach(r => r.addEventListener("change", e => { state.scale = e.target.value; paint(); }));
document.querySelectorAll("input[name=sort]").forEach(r => r.addEventListener("change", e => { state.sort = e.target.value; inspect(); }));
const tip = document.getElementById("tip");
const flagBox = $("flag"), setFlag = () => seqs.classList.toggle("flag", !!ALT && flagBox.checked);
flagBox.addEventListener("change", setFlag); setFlag();
paint();

seqs.addEventListener("click", e => {
  const t = e.target.closest("[data-c]"); if (!t) return;
  const c = +t.dataset.c;
  if (t.dataset.p) setPin(c, state.sel !== null && resPos[state.sel][c] !== null ? state.sel : null);
  else setPin(c, t.dataset.s !== undefined ? +t.dataset.s : null);
});
$("irows").addEventListener("click", e => {
  const a = e.target.closest("[data-goto]");
  if (a) { e.preventDefault(); setPin(+a.dataset.goto, +a.dataset.s); return; }
  const tr = e.target.closest("tr[data-s]"); if (tr) setPin(state.pin, +tr.dataset.s === state.sel ? null : +tr.dataset.s);
});
$("irows").addEventListener("mouseover", e => { const tr = e.target.closest("tr[data-s]"); setHov(tr ? +tr.dataset.s : null); });
$("irows").addEventListener("mouseleave", () => setHov(null));
$("mat").addEventListener("mousemove", e => {
  const p = matAt(e);
  if (!p) { tip.style.display = "none"; setHov(null); return; }
  const [a, b] = p, c = state.pin, A = order[a], B = order[b], lab = o => `${esc(D.names[o.s])} ${D.rows[o.s][c]}${resPos[o.s][c]}`;
  setHov(A.s);
  placeTip(e, a === b ? `<b>${lab(A)}</b><br>mean cosine to rest of column ${fmt(A.v)}`
    : `<b>${lab(A)}</b><br>${lab(B)}<br>cosine ${deq(PAIR[matGeo.off + A.i * matGeo.k + B.i]).toFixed(2)}`);
});
$("mat").addEventListener("mouseleave", () => { tip.style.display = "none"; setHov(null); });
$("mat").addEventListener("click", e => { const p = matAt(e); if (p) setPin(state.pin, order[p[0]].s); });
const step = d => { if (state.pin === null) return; const c = Math.max(0, Math.min(L - 1, state.pin + d));
  setPin(c, state.sel !== null && resPos[state.sel][c] !== null ? state.sel : null); };
$("prev").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));
$("close").addEventListener("click", () => setPin(null));
document.addEventListener("keydown", e => {
  if (state.pin === null || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
  if (e.key === "ArrowLeft") { step(-1); e.preventDefault(); }
  else if (e.key === "ArrowRight") { step(1); e.preventDefault(); }
  else if (e.key === "Escape") setPin(null);
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", drawMat);

let hl = [];
seqs.addEventListener("mousemove", e => {
  const t = e.target.closest("[data-c]");
  hl.forEach(x => x.classList.remove("hl")); hl = [];
  if (!t) { tip.style.display = "none"; return; }
  const c = +t.dataset.c;
  rowEls.forEach(el => { el.children[c].classList.add("hl"); hl.push(el.children[c]); });
  let html = `<b>Column ${c + 1}</b> · ${D.count[c]}/${n} residues<br>column cosine ${fmt(D.column[c])}`;
  if (t.dataset.p && state.sel !== null) {
    const s = state.sel, pc = state.pin, v = profile(s, pc)[c];
    html += `<br>${esc(D.names[s])} ${D.rows[s][pc]}${resPos[s][pc]} vs. this column: ${fmt(v)}${c === pc ? " (its own)" : ""}`;
  } else if (t.dataset.s !== undefined) {
    const s = +t.dataset.s, p = resPos[s][c];
    html += p === null ? `<br>${esc(D.names[s])}: gap`
      : `<br>${esc(D.names[s])} ${D.rows[s][c]}${p}: residue cosine ${fmt(D.residue[s][c])}`;
    if (p !== null && ALT && ALT.col[s][c] !== null)
      html += `<br>best other column ${ALT.col[s][c] + 1}: ${fmt(ALT.score[s][c])}${misfit(s, c) ? " ▲ higher" : ""}`;
  }
  placeTip(e, html);
});
seqs.addEventListener("mouseleave", () => { tip.style.display = "none"; hl.forEach(x => x.classList.remove("hl")); });
</script>
</body>
</html>
"""
