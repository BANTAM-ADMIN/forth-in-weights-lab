const repo = "DevParker/Forth-in-Weights-Qwen3-0.6B-GGUF";
const file = "forth-controller-0.6b-f16.gguf";
const url = "https://huggingface.co/" + repo + "/resolve/61a472b580f2d3968eb5a5d28faf295e0d03bd5b/" + file;
const runtime = "https://cdn.jsdelivr.net/npm/@wllama/wllama@4.0.0/esm/";
const id = name => document.getElementById(name);
let model;
let programs;

async function load(localFile) {
  id("choose").disabled = id("load").disabled = true;
  const meter = id("progress");
  meter.hidden = false;
  meter.removeAttribute("value");
  id("status").textContent = localFile ? "Loading the GGUF into browser memory…" : "Opening the model download…";
  try {
    if (localFile && localFile.size !== 1924662048) throw new Error("Choose the released 0.6B F16 GGUF (1,924,662,048 bytes).");
    const {Wllama} = await import(runtime + "index.js");
    const headers = await fetch("programs.json");
    if (!headers.ok) throw new Error("The Forth programs could not be loaded.");
    programs = await headers.json();
    model = new Wllama({default:runtime + "wasm/wllama.wasm"});
    const settings = {n_ctx:512,n_threads:1,n_gpu_layers:0,n_batch:128};
    if (localFile) {
      await model.loadModel([localFile], settings);
    } else {
      await model.loadModelFromUrl(url, {...settings,progressCallback: ({loaded,total}) => {
        if (total) meter.value = loaded/total;
        id("status").textContent = loaded < total ? "Downloading " + Math.floor(loaded/1e6) + " / " + Math.round(total/1e6) + " MB" : "Starting the browser CPU runtime…";
      }});
    }
    meter.hidden=true;
    id("status").textContent = "Ready · Qwen3-0.6B on your CPU";
    id("controls").disabled = false;
  } catch (e) {
    meter.hidden = true;
    id("status").textContent = "Could not load the model. " + e.message + " You can download the GGUF from the model card and use Open local GGUF.";
    if (model) {try {await model.exit();} catch {} model = null;}
    id("choose").disabled = id("load").disabled = false;
  }
}
id("load").onclick = () => load();
id("choose").onclick = () => id("file").click();
id("file").onchange = () => {if(id("file").files[0]) load(id("file").files[0]);};
id("ask").onsubmit = async e => {
  e.preventDefault();
  id("controls").disabled = true;
  id("reply").textContent="Generating on your CPU…";
  id("timing").textContent="";
  try {
    const header = programs[id("word").value][id("event").value];
    const q = "Answer with an action. Begin your response with the word Action. " + id("question").value;
    const prompt = "<|im_start|>system\n" + header + "\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    const start=performance.now();
    const result=await model.createCompletion({prompt,max_tokens:24,temperature:0,seed:1});
    id("reply").textContent=result.choices[0].text;
    id("timing").textContent=result.usage.completion_tokens+" generated tokens · "+((performance.now()-start)/1000).toFixed(1)+" s";
  } catch (e) {id("reply").textContent="Generation failed: "+e.message;}
  finally {id("controls").disabled=false;}
};
