"""The recorded drawing (fiw/draw35.py) as one static page that replays it.  Run on the host; it only reads and writes files.

    python3 fiw/draw_page.py out/draw/replay.json out/draw/forth-mandelbrot.html
"""
import json
import sys

PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Forth Mandelbrot Replay</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>
/* Layout: one column; a bench of picture beside trace on a wide screen, stacked on a narrow one. */
:root {
  --bg: #f2f4f7; --panel: #ffffff; --ink: #17212c; --muted: #5a6877; --line: #d5dbe3; --accent: #0b6e80; --out: #a8500a; --out-bg: #fbeedd;
  --sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif; --mono: "IBM Plex Mono", ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #0d131a; --panel: #141c26; --ink: #dde5ee; --muted: #8d9aab; --line: #263241; --accent: #57c4d6; --out: #f2b56b; --out-bg: #2c2314; color-scheme: dark } }
:root[data-theme="dark"] {
  --bg: #0d131a; --panel: #141c26; --ink: #dde5ee; --muted: #8d9aab; --line: #263241; --accent: #57c4d6; --out: #f2b56b; --out-bg: #2c2314; color-scheme: dark }
body { background: var(--bg); color: var(--ink); font-family: var(--sans); font-size: 16px; line-height: 1.55;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 28px 56px; }
main { max-width: 1080px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }
h1 { font-size: 1.7rem; line-height: 1.2; font-weight: 600; margin: 0; text-wrap: balance; }
h2 { font-size: 1.05rem; font-weight: 600; margin: 0 0 6px; }
p { margin: 0; max-width: 68ch; }
.lede { color: var(--muted); }
.controls { display: flex; flex-wrap: wrap; gap: 10px 14px; align-items: center; }
button, select { font: 500 0.95rem var(--sans); color: var(--ink); background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 7px 14px; cursor: pointer; }
button.go { background: var(--accent); border-color: var(--accent); color: var(--bg); min-width: 5.5em; }
button:focus-visible, select:focus-visible, input:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.controls label { color: var(--muted); font-size: 0.9rem; display: flex; gap: 8px; align-items: center; }
#where { flex: 1 1 220px; min-width: 0; accent-color: var(--accent); }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 4px 22px; border-block: 1px solid var(--line); padding-block: 12px; }
.stats div { display: flex; flex-direction: column; min-width: 0; }
.stats span { color: var(--muted); font-size: 0.8rem; letter-spacing: 0.04em; text-transform: uppercase; }
.stats b { font: 500 1.25rem var(--mono); font-variant-numeric: tabular-nums; }
.bench { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(0, 1fr); gap: 20px; align-items: start; }
@media (max-width: 820px) { .bench { grid-template-columns: minmax(0, 1fr); } }
figure { margin: 0; min-width: 0; }
canvas { display: block; width: 100%; max-width: 100%; aspect-ratio: 2 / 1; image-rendering: pixelated; background: var(--line); border-radius: 4px; }
figcaption, .note { color: var(--muted); font-size: 0.85rem; margin-top: 8px; }
.trace { background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 12px 14px; min-width: 0; }
.trace ol { list-style: none; margin: 0; padding: 0; font: 400 0.8rem/1.75 var(--mono); overflow-x: auto; white-space: nowrap; }
.trace li { padding: 0 6px; color: var(--muted); }
.trace li.out { color: var(--out); background: var(--out-bg); border-radius: 3px; font-weight: 500; }
.trace li.gap { color: var(--line); letter-spacing: 0.3em; }
pre { font: 400 0.82rem/1.6 var(--mono); background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 12px 14px; margin: 0; overflow-x: auto; }
.two { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 22px; }
.two > div { min-width: 0; display: flex; flex-direction: column; gap: 8px; }
table { border-collapse: collapse; font-size: 0.92rem; width: 100%; }
td { padding: 5px 0; border-bottom: 1px solid var(--line); vertical-align: top; }
td:last-child { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; padding-left: 14px; white-space: nowrap; }
@media (prefers-reduced-motion: reduce) { * { scroll-behavior: auto; } }
</style>
<main>
  <header>
    <h1>A Mandelbrot set, drawn by Forth running inside a model&rsquo;s weights</h1>
  </header>
  <p class="lede">A Forth program computed these 2,048 escape counts. A reference VM proposed blocks of execution trace, and the transformer predicted every next token in the recorded drawing. Scrub to any pixel to see its machine instructions.</p>
  <div class="controls">
    <button class="go" id="play" type="button">Replay</button>
    <label for="speed">Speed <select id="speed"><option value="1">as it ran</option><option value="10">10&times;</option><option value="60" selected>60&times;</option><option value="300">300&times;</option></select></label>
    <input id="where" type="range" min="0" max="1000" value="1000" aria-label="Position in the run">
  </div>
  <div class="stats" aria-live="off">
    <div><span>Instructions</span><b id="s-i">0</b></div>
    <div><span>Tokens written</span><b id="s-t">0</b></div>
    <div><span>Model&rsquo;s time</span><b id="s-m">0:00</b></div>
    <div><span>Points drawn</span><b id="s-p">0</b></div>
  </div>
  <div class="bench">
    <figure>
      <canvas id="pic" width="64" height="32" role="img" aria-label="The Mandelbrot set, 64 by 32 points, filling in row by row"></canvas>
      <figcaption>64 by 32 points. Colour is how many steps a point took to escape, up to 15; black represents a count of 16. The numbers are 16-bit fixed point, 64 to the unit, which is why the edge is blocky.</figcaption>
    </figure>
    <div class="trace">
      <h2>The machine&rsquo;s trace at this point</h2>
      <ol id="trace"></ol>
      <p class="note">One line is one instruction: each cell it changed (<code>@pc</code> the program counter, <code>@ds</code> the data stack, <code>@sp</code> its depth), then <code>STEP</code>. Six lines from early in this point&rsquo;s sum, then the one that sends its count out of the character port, <code>@out</code>. That value is the pixel. The whole trace is <span id="n-t"></span> tokens; this page keeps seven lines a point.</p>
    </div>
  </div>
  <div class="two">
    <div>
      <h2>The program</h2>
      <p>The drawing definitions were typed at the machine&rsquo;s Forth kernel and compiled in its running memory. There is no display: <code>emit</code> sends one value a point through the character port.</p>
      <pre id="words"></pre>
    </div>
    <div>
      <h2>The run</h2>
      <table><tbody id="facts"></tbody></table>
      <p class="note">A reference copy of the machine ran ahead and the model was given its trace a few thousand tokens at a time; every token had to be the one the model itself says next, or the run stops. Writing each token alone, the model is right too and about a hundred times slower.</p>
    </div>
  </div>
</main>
<script>
const D = /*DATA*/;
const RAMP = ["#000000","#1b1464","#27208f","#2b3bb5","#2460c8","#1b84c9","#17a3b8","#1fbb9b","#46cd78","#83d955","#bfdf3e","#ecd737","#f7b733","#f48f2f","#ea6331","#d93a34","#0a0d12"];
const W = D.wide, H = D.high, N = D.pixels.length, TOTAL = D.tokens, RATE = D.tokens / D.model_seconds;
const pic = document.getElementById("pic"), ctx = pic.getContext("2d");
const el = id => document.getElementById(id), fmt = n => Math.round(n).toLocaleString("en-US");
let cur = TOTAL, shown = 0, playing = false, last = 0;
function clock(s) { const m = Math.floor(s / 60); return m + ":" + String(Math.floor(s % 60)).padStart(2, "0"); }
function paint(to) {
  if (to < shown) { ctx.clearRect(0, 0, W, H); shown = 0; }
  for (; shown < to; shown++) { ctx.fillStyle = RAMP[D.pixels[shown][2]]; ctx.fillRect(shown % W, Math.floor(shown / W), 1, 1); }
}
function trace(k) {
  const ol = el("trace"); ol.textContent = "";
  if (k < 0) { const li = document.createElement("li"); li.textContent = "(nothing drawn yet)"; ol.appendChild(li); return; }
  D.lines[k].forEach((r, j, all) => {
    if (j === all.length - 1 && all.length > 1) { const g = document.createElement("li"); g.className = "gap"; g.textContent = "···"; ol.appendChild(g); }
    const li = document.createElement("li"); li.textContent = D.recs[r]; if (j === all.length - 1) li.className = "out"; ol.appendChild(li);
  });
}
function show() {
  let lo = 0, hi = N;                                           // points whose token has been reached
  while (lo < hi) { const mid = (lo + hi) >> 1; if (D.pixels[mid][1] <= cur) lo = mid + 1; else hi = mid; }
  paint(lo); trace(lo - 1);
  const frac = cur / TOTAL;
  el("s-i").textContent = fmt(lo ? (cur >= TOTAL ? D.instructions : D.pixels[lo - 1][0]) : 0);
  el("s-t").textContent = fmt(cur); el("s-m").textContent = clock(frac * D.model_seconds); el("s-p").textContent = fmt(lo) + " / " + fmt(N);
  el("where").value = Math.round(frac * 1000);
}
function tick(now) {
  if (!playing) return;
  cur = Math.min(TOTAL, cur + RATE * Number(el("speed").value) * Math.min(0.1, (now - last) / 1000)); last = now; show();
  if (cur >= TOTAL) { playing = false; el("play").textContent = "Replay"; return; }
  requestAnimationFrame(tick);
}
el("play").addEventListener("click", () => {
  if (playing) { playing = false; el("play").textContent = "Play"; return; }
  if (cur >= TOTAL) cur = 0;
  playing = true; el("play").textContent = "Pause"; last = performance.now(); requestAnimationFrame(tick);
});
el("where").addEventListener("input", e => { cur = TOTAL * Number(e.target.value) / 1000; show(); });
el("words").textContent = D.words.trim();
el("n-t").textContent = fmt(TOTAL);
[["Instructions run", fmt(D.instructions)], ["Tokens in the trace", fmt(D.tokens)], ["Checked as the model’s own", fmt(D.checked)], ["Tokens wrong", "0"],
 ["Model’s time", clock(D.model_seconds)], ["Tokens a second", fmt(RATE)], ["Tokens an instruction", (D.tokens / D.instructions).toFixed(1)],
 ["Tokens checking the compilation", D.compiled ? fmt(D.compiled) : "kept from an earlier run"]]
  .forEach(([a, b]) => { const tr = document.createElement("tr"); [a, b].forEach(t => { const td = document.createElement("td"); td.textContent = t; tr.appendChild(td); }); el("facts").appendChild(tr); });
show();
</script>
"""

if __name__ == "__main__":
    d = json.load(open(sys.argv[1]))
    # Historical reference-only captures also incremented the model counter.
    if d.get("execution_mode") == "reference_only" or not d.get("model_seconds") or d["tokens_checked_as_the_models_own"] != d["tokens"]:
        sys.exit("This model-verified replay needs a fully model-checked drawing capture.")
    recs, index, lines = [], {}, []
    for p in d["pixels"]:
        lines.append([index.setdefault(s, len(index)) for s in p["s"]])
    recs = sorted(index, key=index.get)
    data = {"wide": d["wide"], "high": d["high"], "instructions": d["instructions"], "tokens": d["tokens"],
            "checked": d["tokens_checked_as_the_models_own"], "model_seconds": max(d["model_seconds"], 1), "compiled": d.get("tokens_compiling_the_words", 0),
            "words": d["words"], "pixels": [[p["i"], p["t"], p["v"]] for p in d["pixels"]], "recs": recs, "lines": lines}
    open(sys.argv[2], "w").write(PAGE.replace("/*DATA*/", json.dumps(data, separators=(",", ":"))))
    print(f"{len(d['pixels']):,} points, {len(recs):,} different trace lines, {len(open(sys.argv[2]).read()) // 1024:,} KB")
