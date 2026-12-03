"""Answer a few typed questions with the PyTorch runtime.

    python examples/python_answer.py models/decidora-13.8m-stage18/int8
"""

from __future__ import annotations

import sys

from decidora import from_pretrained

bundle = sys.argv[1] if len(sys.argv) > 1 else "fixtures/toy"
pipe = from_pretrained(bundle)

state = "Book a table for four on Friday at 7:30. Meet at the Grand Hotel."
answers = pipe.answer(
    state,
    [
        {"type": "span", "text": "Extract the time."},
        {"type": "noul", "text": "This message is a booking."},
        {
            "type": "choice",
            "text": "Which app should handle this?",
            "options": ["calendar", "restaurants", "music", "notes"],
        },
    ],
)

for answer in answers:
    print(answer)
