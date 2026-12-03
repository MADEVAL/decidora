"""Entity generation for synthetic Decidora examples."""

from __future__ import annotations

import random
from typing import Sequence

try:
    from mimesis import Generic
    from mimesis.locales import Locale
except ImportError:  # pragma: no cover - optional dependency
    Generic = None
    Locale = None

NAMES = [
    "Sam", "Priya", "Alex", "Maria", "Noah", "Lena", "Omar", "Zoe", "Ivan", "Maya",
    "Leo", "Nina", "Tariq", "Elena", "Jonas", "Aisha", "Victor", "Sofia", "Daniel", "Ruth",
    "Kai", "Amara", "Peter", "Lucy", "Hugo", "Iris", "Milo", "Nora", "Felix", "Ada",
]
PLACES = [
    "the station", "downtown", "the airport", "the office", "the park", "Main Street",
    "the Grand Hotel", "the river", "the museum", "the market", "the library", "the cafe",
    "the gym", "the clinic", "the beach", "the square", "the old town", "the harbor",
]
TIMES = [
    "7:30", "8am", "9am", "9:30", "10am", "10:30", "11am", "noon", "12:30", "1pm",
    "1:30", "2pm", "3pm", "3:45pm", "4pm", "5pm", "5:30", "6pm", "6:30", "7pm",
    "7:15", "8pm", "8:30", "9pm", "10pm", "midnight",
]
DAYS = [
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "tomorrow", "next week", "next Monday", "next Friday", "this weekend", "today", "tonight",
]
FOODS = [
    "pizza", "sushi", "tacos", "pasta", "a burger", "ramen", "salad", "curry", "rice",
    "noodles", "a sandwich", "soup", "steak", "fish", "chicken", "breakfast", "coffee",
    "tea", "cake", "bread",
]
ITEMS = [
    "milk", "bread", "eggs", "coffee", "rice", "butter", "cheese", "apples", "bananas",
    "tomatoes", "onions", "potatoes", "pasta", "sugar", "salt", "tea", "juice", "water",
    "paper", "pens", "batteries", "soap", "tissues", "a notebook", "a charger", "a ticket",
]
AMOUNTS = [
    "$5", "$12", "$20", "$25", "$40", "$50", "$75", "$90", "$120", "$150",
    "$200", "$250", "$300", "$500", "€10", "€25", "€50", "£15", "£30", "¥100",
]
DATES = [
    "March 14", "April 2", "May 9", "June 1", "July 4", "August 12", "September 3",
    "October 10", "November 21", "December 5", "January 8", "February 17", "March 30",
    "April 15", "May 22", "June 18", "July 27", "August 6", "September 19", "October 24",
]
EMAILS = ["a@b.co", "x@y.io", "sam@ex.co", "info@ex.io", "help@x.co", "team@ab.io"]
PHONES = ["555-0142", "555-0199", "555-0123", "555-0177", "555-0108", "555-0164"]
URLS = ["x.co", "ex.io", "ab.co", "go.to", "bit.ly"]
ROOMS = ["4B", "12A", "7C", "3D", "9A", "15B"]
ORDERS = ["#A-77812", "#B-1042", "#C-9910", "#D-2231", "#E-4815", "#F-6620"]


class Entities:
    """Random entities. Mimesis is used when installed, lists are the fallback."""

    def __init__(self, seed: int = 0, use_mimesis: bool = True) -> None:
        self.rng = random.Random(seed)
        self._fake = None
        if use_mimesis and Generic is not None and Locale is not None:
            self._fake = Generic(Locale.EN, seed=seed)

    def _pick(self, values: Sequence[str]) -> str:
        return self.rng.choice(list(values))

    def name(self) -> str:
        if self._fake is not None:
            return self._fake.person.full_name()
        return self._pick(NAMES)

    def place(self) -> str:
        if self._fake is not None:
            return self._fake.address.city()
        return self._pick(PLACES)

    def email(self) -> str:
        if self._fake is not None:
            return self._fake.person.email()
        return self._pick(EMAILS)

    def phone(self) -> str:
        if self._fake is not None:
            return self._fake.person.phone_number()
        return self._pick(PHONES)

    def time(self) -> str:
        return self._pick(TIMES)

    def day(self) -> str:
        return self._pick(DAYS)

    def food(self) -> str:
        return self._pick(FOODS)

    def item(self) -> str:
        return self._pick(ITEMS)

    def amount(self) -> str:
        return self._pick(AMOUNTS)

    def date(self) -> str:
        return self._pick(DATES)

    def url(self) -> str:
        return self._pick(URLS)

    def room(self) -> str:
        return self._pick(ROOMS)

    def order(self) -> str:
        return self._pick(ORDERS)
