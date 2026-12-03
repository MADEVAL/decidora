// JS e2e benchmark over noul cases.
//   node bench.mjs <bundle> <cases.jsonl> <iters>
// Prints one JSON object per case: {"p": number, "ms": [..]}.
import { readFile } from "node:fs/promises";
import { Decidora } from "./decidora.mjs";

const [bundle, casesPath, rawIters] = process.argv.slice(2);
const iters = Math.max(1, Number(rawIters || 10));
if (!bundle || !casesPath) {
  console.error("usage: node bench.mjs <bundle> <cases.jsonl> <iters>");
  process.exit(2);
}

const started = performance.now();
const model = await Decidora.load(bundle.endsWith("/") ? bundle : `${bundle}/`);
const loadMs = performance.now() - started;
const text = await readFile(casesPath, "utf8");
for (const line of text.split(/\r?\n/)) {
  if (!line.trim()) continue;
  const item = JSON.parse(line);
  const questions = [{ task: "noul", text: item.text || "This message is spam.", options: [] }];
  model.answer(item.state, questions);
  const times = [];
  let probability = 0;
  for (let index = 0; index < iters; index++) {
    const start = performance.now();
    const answer = model.answer(item.state, questions)[0];
    times.push(performance.now() - start);
    probability = answer.p;
  }
  console.log(JSON.stringify({ p: probability, ms: times }));
}
console.error(JSON.stringify({ load_ms: loadMs }));
