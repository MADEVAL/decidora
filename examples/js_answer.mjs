// Answer typed questions with the JavaScript port.
//   node examples/js_answer.mjs [bundle]
import { Decidora } from "../ports/js/decidora.mjs";

const bundle = process.argv[2] || "fixtures/toy";
const model = await Decidora.load(bundle);

const answers = model.answer("Meet at 6pm in the lobby", [
  { task: "span", text: "Extract the time." },
  { task: "noul", text: "This is a meeting." },
  {
    task: "choice",
    text: "Which app should handle this?",
    options: ["calendar", "reminders", "music", "notes"],
  },
]);

console.log(JSON.stringify(answers, null, 2));
