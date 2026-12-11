"use strict";

async function start() {
  const response = await fetch("showcase/captures.json");
  if (!response.ok) throw new Error("Capture unavailable");
  const run = await response.json();
  const colors = ["#18252e","#222d43","#304663","#435f79","#467b88","#4c9497","#69afa2","#9fc6a5","#cdd5a6","#f1dc9e","#f7c282","#efa47a","#dc837e","#c97486","#b886a8","#d2adc0","#13151d"];
  const canvas = document.querySelector("#frame");
  const ctx = canvas.getContext("2d");
  const scrub = document.querySelector("#scrub");
  const play = document.querySelector("#play");
  const format = n => n.toLocaleString("en-US");
  let handle = 0;

  function paint(position) {
    ctx.fillStyle = "#161b20";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    for (let i = 0; i < position; i++) {
      ctx.fillStyle = colors[run.pixels[i][0]];
      ctx.fillRect(i % 64, Math.floor(i / 64), 1, 1);
    }
    scrub.value = position;
    document.querySelector("#pixel").textContent = format(position) + " / 2,048";
    const instruction = position === run.pixels.length ? run.instructions : position ? run.pixels[position-1][1] : 0;
    document.querySelector("#inst").textContent = format(instruction) + " instructions";
  }
  function stop() {
    cancelAnimationFrame(handle);
    handle = 0;
    play.textContent = Number(scrub.value) === run.pixels.length ? "▶ Replay frame" : "▶ Play";
  }
  play.addEventListener("click", () => {
    if (handle) { stop(); return; }
    let position = Number(scrub.value);
    if (position === run.pixels.length) { position = 0; paint(0); }
    const start = performance.now();
    const initialTime = position ? run.pixels[position-1][2] : 0;
    play.textContent = "Ⅱ Pause";
    function tick(now) {
      const elapsed = initialTime + (now-start)*120;
      while (position < run.pixels.length && run.pixels[position][2] <= elapsed) position++;
      paint(position);
      if (position < run.pixels.length) handle = requestAnimationFrame(tick);
      else stop();
    }
    handle = requestAnimationFrame(tick);
  });
  scrub.addEventListener("input", () => { stop(); paint(Number(scrub.value)); });
  function verdict() {
    const event = Number(document.querySelector('input[name="event"]:checked').value);
    const word = document.querySelector('input[name="word"]:checked').value;
    const row = run.replies.find(r => r.event === event && r.word === word);
    document.querySelector("#command").textContent = row.command;
    document.querySelector("#raw").textContent = row.raw;
  }
  document.querySelectorAll('input[type="radio"]').forEach(el => el.addEventListener("change", verdict));
  paint(run.pixels.length);
  verdict();
}
start().catch(() => {
  document.querySelector("#raw").textContent = "The capture could not be loaded. Use the full replay links to inspect either experiment.";
});
