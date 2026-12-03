// Load the Decidora bundle from disk and answer one question of each type.
//   node ports/js/example.mjs [bundle]
import { fileURLToPath } from "node:url";
import { Decidora } from "./decidora.mjs";

const fallback = fileURLToPath(new URL("../../fixtures/toy/", import.meta.url));
const bundle = process.argv[2] || fallback;
const model = await Decidora.load(bundle);

const state = "Meet Priya at 6pm at the Grand Hotel to pay $75 for the deposit.";
const questions = [
  {
    task: "choice",
    text: "Which app should handle this?",
    options: ["calendar", "reminders", "music", "weather", "restaurants", "messages", "notes", "search"],
  },
  { task: "noul", text: "This message is urgent." },
  {
    task: "score",
    text: "How urgent is this message?",
    options: ["low", "medium", "high", "critical"],
  },
  { task: "span", text: "Extract the place." },
];

// One encoder pass, four isolated questions.
const answers = model.answer(state, questions);

console.log(JSON.stringify({ bundle, state, answers }, null, 2));
