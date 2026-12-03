// Compare the JavaScript port with golden outputs from conformance.py.
//   node ports/js/conformance.mjs golden.json
import { readFile } from "node:fs/promises";
import { Decidora } from "./decidora.mjs";

const TOLERANCE = 1e-4;
const goldenPath = process.argv[2];
if (!goldenPath) {
  console.error("usage: node conformance.mjs golden.json [bundle]  (create it with conformance.py)");
  process.exit(2);
}

const golden = JSON.parse(await readFile(goldenPath, "utf8"));
const loadStart = performance.now();
const model = await Decidora.load(process.argv[3] || golden.bundle);
console.log(`loaded ${model.tensors.size} tensors in ${(performance.now() - loadStart).toFixed(0)} ms`);

const maxDiff = (left, right) =>
  Math.max(...left.map((value, index) => Math.abs(value - right[index])));

function compare(result, expected, task) {
  const problems = [];
  let deviation = 0;
  if (result.type !== task) problems.push(`type ${result.type}`);
  if (task === "choice" || task === "score") {
    deviation = maxDiff(result.probabilities, expected.probabilities);
    if (result.pick !== expected.pick) problems.push(`pick ${result.pick} != ${expected.pick}`);
    if (Math.abs(result.confidence - expected.confidence) > TOLERANCE) problems.push("confidence");
    if (task === "score" && Math.abs(result.score - expected.score) > TOLERANCE) problems.push("score");
  } else if (task === "noul") {
    deviation = Math.abs(result.p - expected.p);
  } else {
    deviation = Math.max(
      Math.abs(result.p_present - expected.p_present),
      Math.abs(result.p_span - expected.p_span),
    );
    if (result.tok[0] !== expected.tok[0] || result.tok[1] !== expected.tok[1]) {
      problems.push(`tok ${result.tok} != ${expected.tok}`);
    }
    if (result.text !== expected.text) {
      problems.push(`text ${JSON.stringify(result.text)} != ${JSON.stringify(expected.text)}`);
    }
  }
  if (deviation > TOLERANCE) problems.push(`deviation ${deviation.toExponential(2)}`);
  return { problems, deviation };
}

const stats = {};
let exactLayouts = 0;
let failures = 0;
let worst = 0;
const started = performance.now();

for (const item of golden.examples) {
  const { task, state, text, options } = item.input;
  stats[task] ??= { count: 0, worst: 0, failures: 0 };
  stats[task].count++;

  const layout = model._layout(state, [{ task, text, options }]);
  if (
    JSON.stringify(layout.ids) === JSON.stringify(item.ids) &&
    layout.slots[0].answerIndex === item.answer_index &&
    JSON.stringify(layout.slots[0].optionIndices) === JSON.stringify(item.option_indices) &&
    JSON.stringify(layout.stateIds) === JSON.stringify(item.state_ids)
  ) {
    exactLayouts++;
  }

  const result = model.predict(state, { task, text, options });
  const { problems, deviation } = compare(result, item.result, task);
  worst = Math.max(worst, deviation);
  stats[task].worst = Math.max(stats[task].worst, deviation);
  if (problems.length) {
    failures++;
    stats[task].failures++;
    console.log(`FAIL ${task}: ${JSON.stringify(state).slice(0, 70)}: ${problems.join(", ")}`);
  }
}

const elapsed = performance.now() - started;
console.log(`exact layouts ${exactLayouts}/${golden.examples.length}`);
for (const [task, entry] of Object.entries(stats)) {
  console.log(
    `${task}: n=${entry.count} worst=${entry.worst.toExponential(2)} failures=${entry.failures}`,
  );
}
console.log(
  `${golden.examples.length} examples in ${elapsed.toFixed(0)} ms, ` +
  `worst deviation ${worst.toExponential(3)}, failures ${failures}`,
);

if (golden.multi) {
  const { state, questions, answers: expected } = golden.multi;
  const batched = model.answer(state, questions);
  const singles = questions.map((question) => model.predict(state, question));
  const identical = JSON.stringify(batched) === JSON.stringify(singles);
  console.log(`multi: answer() === predict() ${identical}`);
  if (!identical) failures++;
  batched.forEach((result, index) => {
    const task = questions[index].task;
    const multi = compare(result, expected[index], task);
    const single = compare(singles[index], expected[index], task);
    worst = Math.max(worst, multi.deviation, single.deviation);
    if (multi.problems.length || single.problems.length) {
      failures++;
      console.log(
        `FAIL multi q${index} (${task}): ` +
        `${[...multi.problems, ...single.problems].join(", ")}`,
      );
    }
  });
  console.log(
    `multi isolation: ${questions.length} questions, worst deviation ${worst.toExponential(3)}`,
  );
}

if (failures || exactLayouts !== golden.examples.length) {
  console.log("FAIL");
  process.exitCode = 1;
} else {
  console.log("PASS");
}
