"""Self-contained HTML view of an alignment, coloured by embedding consistency."""
from __future__ import annotations

import html
import json
from typing import Sequence

import numpy as np

# Upper edges of the colour bins (cosine); the last bin is open-ended.
BINS = [0.1, 0.2, 0.35, 0.5, 0.65]


def _round(a: np.ndarray):
    return [None if np.isnan(v) else round(float(v), 3) for v in a]


def alignment_html(names: Sequence[str], rows: Sequence[str], residue: np.ndarray, column: np.ndarray,
                   count: np.ndarray, title: str = "vcmsa2 alignment") -> str:
    data = {
        "names": list(names),
        "rows": list(rows),
        "residue": [_round(r) for r in residue],
        "column": _round(column),
        "count": [int(c) for c in count],
        "bins": BINS,
    }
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
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --surface: #1a1a19; --ink: #f0efec; --muted: #a3a29a; --rule: #34332f; --gap: #242422;
    --b0: #0d366b; --b1: #184f95; --b2: #256abf; --b3: #3987e5; --b4: #6da7ec; --b5: #b7d3f6;
    --t0: #f0efec; --t1: #f0efec; --t2: #ffffff; --t3: #ffffff; --t4: #1a1a19; --t5: #1a1a19;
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
.hl { outline: 1px solid var(--ink); outline-offset: -1px; }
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
  <div class="legend" id="legend"></div>
</div>
<div class="scroll"><div class="grid">
  <div class="names" id="names"></div>
  <div class="seqs" id="seqs"></div>
</div></div>
<div id="tip"></div>
<script>
const D = __DATA__;
const n = D.rows.length, L = D.rows[0].length;
let edgesNow = D.bins;
const bin = v => { if (v === null) return -1; let b = 0; while (b < edgesNow.length && v >= edgesNow[b]) b++; return b; };
const quantile = (a, q) => { const s = [...a].sort((x, y) => x - y); const i = (s.length - 1) * q;
  return s[Math.floor(i)] + (s[Math.ceil(i)] - s[Math.floor(i)]) * (i - Math.floor(i)); };
const fmt = v => v === null ? "n/a" : v.toFixed(2);

const scored = D.column.filter(v => v !== null);
const mean = scored.reduce((a, b) => a + b, 0) / Math.max(scored.length, 1);
document.getElementById("summary").textContent =
  `${n} sequences · ${L} columns · mean column cosine ${mean.toFixed(2)}`;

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
names.innerHTML = `<div class="track">column score</div><div class="ruler"></div>` +
  D.names.map(s => `<div>${s.replace(/[<&]/g, c => c === "<" ? "&lt;" : "&amp;")}</div>`).join("");

const track = document.createElement("div"); track.className = "track";
track.innerHTML = D.column.map((v, c) => `<span data-c="${c}">${v === null ? "" : "<i></i>"}</span>`).join("");
const ruler = document.createElement("div"); ruler.className = "row ruler";
ruler.innerHTML = Array.from({length: L}, (_, c) => `<span>${(c + 1) % 10 === 0 ? c + 1 : ""}</span>`).join("");
seqs.append(track, ruler);
const rowEls = D.rows.map((r, s) => {
  const el = document.createElement("div"); el.className = "row";
  el.innerHTML = [...r].map((ch, c) => `<span class="cell" data-s="${s}" data-c="${c}">${ch}</span>`).join("");
  seqs.append(el); return el;
});

const state = {mode: "residue", scale: "relative"};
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
}
document.querySelectorAll("input[name=mode]").forEach(r => r.addEventListener("change", e => { state.mode = e.target.value; paint(); }));
document.querySelectorAll("input[name=scale]").forEach(r => r.addEventListener("change", e => { state.scale = e.target.value; paint(); }));
paint();

const tip = document.getElementById("tip");
let hl = [];
seqs.addEventListener("mousemove", e => {
  const t = e.target.closest("[data-c]");
  hl.forEach(x => x.classList.remove("hl")); hl = [];
  if (!t) { tip.style.display = "none"; return; }
  const c = +t.dataset.c;
  rowEls.forEach(el => { el.children[c].classList.add("hl"); hl.push(el.children[c]); });
  let html = `<b>Column ${c + 1}</b> · ${D.count[c]}/${n} residues<br>column cosine ${fmt(D.column[c])}`;
  if (t.dataset.s !== undefined) {
    const s = +t.dataset.s, p = resPos[s][c];
    html += p === null ? `<br>${D.names[s]}: gap`
      : `<br>${D.names[s]} ${D.rows[s][c]}${p}: residue cosine ${fmt(D.residue[s][c])}`;
  }
  tip.innerHTML = html; tip.style.display = "block";
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8);
  tip.style.left = x + "px"; tip.style.top = (e.clientY + 16) + "px";
});
seqs.addEventListener("mouseleave", () => { tip.style.display = "none"; hl.forEach(x => x.classList.remove("hl")); });
</script>
</body>
</html>
"""
