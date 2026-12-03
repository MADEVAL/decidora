"""Template-based synthetic examples."""

from __future__ import annotations

import random

from ..data import Example
from .entities import Entities

APPS = ["calendar", "reminders", "music", "weather", "restaurants", "messages", "notes", "search"]

APP_TEMPLATES = {
    "restaurants": [
        "Book a table for {n} at an Italian place near {place}",
        "Find {food} near {place}",
        "Order {food} for {n} people",
        "Reserve dinner at {place} on {day} at {time}",
        "Find a good restaurant in {place}",
        "Is there a good {food} place near {place}?",
    ],
    "reminders": [
        "Remind me to call {name} at {time}",
        "Set an alarm for {time} tomorrow",
        "Don't forget to buy {item}",
        "Remind me to email {name} on {day}",
        "Wake me up at {time}",
        "Remind me to pick up {item} after work",
    ],
    "calendar": [
        "Meeting with {name} on {day} at {time}",
        "Add the dentist appointment to my calendar",
        "Schedule a call with {name} for {day}",
        "Put the team sync on {day} at {time}",
        "Add {name}'s birthday to my calendar",
        "Block {time} on {day} for the project review",
    ],
    "music": [
        "Play some jazz",
        "Put on the new album by {name}",
        "Next song please",
        "Play my running playlist",
        "Start the music for the party",
        "Play something relaxing",
    ],
    "weather": [
        "Will it rain in {place} tomorrow?",
        "What is the weather in {place}?",
        "Temperature in {place} this weekend",
        "Is it windy in {place} today?",
        "Do I need an umbrella in {place}?",
        "Show the forecast for {place}",
    ],
    "messages": [
        "Text {name} that I will be late",
        "Message {name} about the meeting",
        "Tell {name} the train is delayed",
        "Send {name} the address",
        "Ask {name} to call me back",
        "Reply to {name} that I agree",
    ],
    "notes": [
        "Add {item} and {item2} to my shopping list",
        "Note: call the plumber",
        "Remember to buy {item}",
        "Write down the code for the gate",
        "Save this idea for later",
        "Add {item} to the weekend list",
    ],
    "search": [
        "Search for the best {food} recipe",
        "Look up the train schedule",
        "Google the opening hours of the museum",
        "Find a tutorial for Python",
        "Search for flights to {place}",
        "Look up the address of the clinic",
    ],
}

NOUL_GROUPS = [
    (1, "This message is spam.", [
        "Your account will be locked. Verify your password at https://secure.example/login",
        "You won a {amount} gift card. Claim it now at https://prize.example",
        "Final notice: pay the delivery fee today or the parcel returns.",
        "Confirm your banking details to receive the refund.",
        "Your parcel is held at customs. Pay {amount} at https://delivery.example",
        "Congratulations, you are selected for a special bonus. Reply now.",
        "Your subscription expired. Enter your card number to continue.",
        "Urgent: your mailbox is full. Log in at https://mail-check.example",
        "{name}, your invoice is overdue. Pay immediately at https://pay.example",
        "Security alert: unusual login from {place}. Confirm your password now.",
    ]),
    (0, "This message is spam.", [
        "The team lunch is on {day} at {time} in the usual place.",
        "I pushed the report to the shared folder. Please review it.",
        "The train is delayed by ten minutes.",
        "Can we move the meeting to {day} afternoon?",
        "The invoice for last month is attached.",
        "Your appointment is confirmed for {day} at {time}.",
        "I will be working from home tomorrow.",
        "The library books are due next week.",
        "{name} will join the call from {place}.",
        "The draft is ready for your comments.",
        "Thank you for your purchase! Order {order} has shipped.",
        "Your order {order} is on the way. Estimated arrival: {date}.",
        "Your receipt for order {order} is available in account settings.",
        "Order {order} was delivered. Thank you for shopping with us.",
    ]),
    (1, "This message is urgent.", [
        "Server down, all hands on deck immediately.",
        "Please call me back as soon as possible.",
        "The client needs an answer today.",
        "Emergency: the alarm is going off.",
        "Production is offline. We need help now.",
        "The deadline is in one hour.",
        "Drop everything and check the dashboard.",
        "The payment failed and the order is blocked.",
    ]),
    (0, "This message is urgent.", [
        "No rush, whenever you have time.",
        "This can wait until next week.",
        "Just sharing for your information.",
        "No action needed, thanks.",
        "We can discuss this at the next meeting.",
        "I will send the details tomorrow.",
        "The report can wait until Friday.",
        "Nothing is broken, just a small update.",
    ]),
    (1, "This message needs a reply.", [
        "Can you send me the file today?",
        "Please confirm the meeting time.",
        "What do you think about the proposal?",
        "Could you review the draft?",
        "Let me know if {day} works for you.",
        "Are you available for a call at {time}?",
        "Please approve the request when you can.",
        "Can you check the numbers before lunch?",
    ]),
    (0, "This message needs a reply.", [
        "FYI, the office is closed tomorrow.",
        "The report is in the shared folder.",
        "Thanks for the update, noted.",
        "The train is delayed by ten minutes.",
        "I have already sent the file.",
        "The meeting notes are attached.",
        "No action needed on your side.",
        "I will handle the follow-up.",
    ]),
]

SENTIMENT_LEVELS = ["very negative", "negative", "neutral", "positive", "very positive"]
SENTIMENT_TEXTS = {
    0: [
        "This is the worst service I have ever had.",
        "Terrible experience, I want a refund.",
        "Absolutely awful and completely useless.",
        "I am furious about this delay.",
        "This was a complete waste of time.",
        "The quality is unacceptable.",
        "I regret buying this product.",
        "Everything went wrong from start to finish.",
    ],
    1: [
        "I am unhappy with the delay.",
        "The quality is disappointing.",
        "The package arrived damaged.",
        "I expected better from this team.",
        "The result is below my expectations.",
        "This could have been handled better.",
        "I am not satisfied with the service.",
        "The experience was frustrating.",
    ],
    2: [
        "The package arrived on time.",
        "The meeting is at ten in the usual room.",
        "The report is ready for review.",
        "I have no strong opinion about it.",
        "The order is confirmed.",
        "Everything looks normal.",
        "The update is available now.",
        "The office is open as usual.",
    ],
    3: [
        "I love this product.",
        "The team did a great job.",
        "The new update works well.",
        "I am happy with the result.",
        "The service was quick and helpful.",
        "This is a useful improvement.",
        "The experience was pleasant.",
        "I would recommend this.",
    ],
    4: [
        "Absolutely fantastic, thank you!",
        "Best purchase I have made this year.",
        "Outstanding work, I am delighted.",
        "Perfect, could not be better.",
        "This exceeded all my expectations.",
        "Brilliant service, truly impressive.",
        "I am thrilled with the result.",
        "Exceptional quality and support.",
    ],
}

URGENCY_LEVELS = ["low", "medium", "high", "critical"]
URGENCY_TEXTS = {
    0: [
        "No rush, next week is fine.",
        "Whenever you have time.",
        "This can wait until later.",
        "No deadline on this one.",
        "Take your time with this.",
        "It is not time sensitive.",
    ],
    1: [
        "Please reply by the end of the week.",
        "It would be good to hear from you soon.",
        "Can we aim for Friday?",
        "A reply this week would help.",
        "Let us discuss it in the next few days.",
        "Please look at this when you can.",
    ],
    2: [
        "The client is waiting for an answer today.",
        "Can you send this before the end of the day?",
        "We need this for tomorrow's meeting.",
        "Please prioritize this request.",
        "This needs attention this afternoon.",
        "Can you finish it before the call?",
    ],
    3: [
        "Server down, all hands on deck immediately.",
        "Emergency: the production system is offline.",
        "Drop everything and fix this now.",
        "Critical failure, respond immediately.",
        "The outage is affecting all users.",
        "We need an answer in the next ten minutes.",
    ],
}

PREFIXES = [
    "", "Hi, ", "Quick note: ", "Heads up: ", "For context, ", "Update: ",
    "A note: ", "Please see: ", "Message: ", "In short: ", "FYI: ", "Reminder: ",
    "Just to confirm: ", "One more thing: ", "Forwarding this: ", "Details: ",
    "Status: ", "Notice: ", "Request: ", "Item: ",
]
SUFFIXES = [
    "", " Thanks.", " Please advise.", " More soon.", " That is all.", " Regards.",
    " End of message.", " See below.", " For your records.", " Details attached.",
    " Best.", " Kind regards.", " Thanks in advance.", " Let me know.", " Update later.",
    " Note attached.", " Message ends.", " Keep me posted.", " FYI.", " Over.",
]


class TemplateGenerator:
    """Generate one example per call with a controlled label."""

    def __init__(self, seed: int = 0, use_mimesis: bool = True) -> None:
        self.rng = random.Random(seed)
        self.entities = Entities(seed=seed, use_mimesis=use_mimesis)

    def _fill(self, template: str) -> str:
        return template.format(
            n=self.rng.randint(2, 12),
            name=self.entities.name(),
            place=self.entities.place(),
            day=self.entities.day(),
            time=self.entities.time(),
            food=self.entities.food(),
            item=self.entities.item(),
            item2=self.entities.item(),
            amount=self.entities.amount(),
            date=self.entities.date(),
            email=self.entities.email(),
            phone=self.entities.phone(),
            url=self.entities.url(),
            room=self.entities.room(),
            order=self.entities.order(),
        )

    def choice(self) -> Example:
        app = self.rng.choice(APPS)
        state = self._fill(self.rng.choice(APP_TEMPLATES[app]))
        return Example(state, "choice", "Which app should handle this?", APPS, APPS.index(app))

    def noul(self) -> Example:
        label, question, templates = self.rng.choice(NOUL_GROUPS)
        state = self.rng.choice(PREFIXES) + self._fill(self.rng.choice(templates)) + self.rng.choice(SUFFIXES)
        return Example(state, "noul", question, [], label)

    def score(self) -> Example:
        if self.rng.random() < 0.5:
            index = self.rng.randrange(len(SENTIMENT_LEVELS))
            text = self.rng.choice(SENTIMENT_TEXTS[index])
            state = self.rng.choice(PREFIXES) + text + self.rng.choice(SUFFIXES)
            return Example(state, "score", "How positive is the tone?", SENTIMENT_LEVELS, index)
        index = self.rng.randrange(len(URGENCY_LEVELS))
        text = self.rng.choice(URGENCY_TEXTS[index])
        state = self.rng.choice(PREFIXES) + text + self.rng.choice(SUFFIXES)
        return Example(state, "score", "How urgent is this?", URGENCY_LEVELS, index)

    def span(self) -> Example | None:
        kind = self.rng.randrange(13)
        if kind == 0:
            expected = self.entities.time()
            state = f"Meet {self.entities.name()} at {expected} at {self.entities.place()}."
            question = "Extract the time."
        elif kind == 1:
            expected = self.entities.date()
            state = f"The {self.rng.choice(['demo', 'meeting', 'appointment', 'call'])} is on {expected}."
            question = "Extract the date."
        elif kind == 2:
            expected = self.entities.amount()
            state = f"Pay {expected} for the {self.entities.item()}."
            question = "Extract the amount."
        elif kind == 3:
            expected = self.entities.name()
            state = f"Ask {expected} about the {self.entities.item()}."
            question = "Extract the name."
        elif kind == 4:
            expected = self.entities.place()
            state = f"Meet at {expected} after lunch."
            question = "Extract the place."
        elif kind == 5:
            expected = self.entities.email()
            state = f"Send it to {expected} before Friday."
            question = "Extract the email address."
        elif kind == 6:
            expected = self.entities.phone()
            state = f"Call {expected} after lunch."
            question = "Extract the phone number."
        elif kind == 7:
            expected = self.entities.url()
            state = f"Open {expected} for details."
            question = "Extract the URL."
        elif kind == 8:
            room = self.entities.room()
            expected = f"room {room}"
            state = f"The meeting is in {expected}."
            question = "Extract the room."
        elif kind == 9:
            expected = self.entities.order()
            state = f"Order {expected} ships on {self.entities.day()}."
            question = "Extract the order number."
        elif kind == 10:
            expected = self.entities.time()
            state = f"The train leaves at {expected} from {self.entities.place()}."
            question = "Extract the time."
        elif kind == 11:
            expected = self.entities.date()
            state = f"Book the room for {expected}."
            question = "Extract the date."
        else:
            expected = None
            state = f"The package arrived on {self.entities.day()}."
            question = "Extract the time."

        if expected is None:
            return Example(state, "span", question, [], None)
        if len(expected) > 16:
            return None
        start = state.lower().find(expected.lower())
        if start < 0:
            return None
        return Example(state, "span", question, [], (start, start + len(expected) - 1))
