"""Fictional support-ticket generator. Every ticket is made up from phrase pools.

The pools overlap on purpose (shared words such as "account", "payment", "page",
"app") and some tickets mix a second topic or contain typos, so the task is not
trivially separable. It is still synthetic: scores on it say little about real
customer tickets.
"""
import random

LABELS = ["billing", "technical_issue", "account_access", "feature_request", "general_question"]

OPENERS = ["Hi team,", "Hello,", "Hey,", "Good morning,", "Hi,", "", "", "Dear support,"]
CLOSERS = ["Thanks.", "Thank you!", "Please help.", "Regards, Sam", "Any update would be great.", "", "", "Appreciate it."]
PRODUCTS = ["the app", "the dashboard", "your service", "the website", "the mobile app", "my workspace"]

CORE = {
    "billing": [
        "I was charged twice for my {plan} subscription this month",
        "my invoice shows the wrong amount for the {plan} plan",
        "I need a refund for a payment I made by mistake",
        "the payment on my card failed but the money left my account",
        "please send me a copy of last month's invoice",
        "why did the price of my {plan} plan go up",
        "I want to cancel my subscription before it renews",
        "there is an unknown charge on my statement from your company",
        "can you change the billing address on my invoices",
        "my coupon code was not applied at checkout",
    ],
    "technical_issue": [
        "{product} crashes every time I open the reports page",
        "the page keeps loading forever and never shows my data",
        "I get an error message when I try to upload a file",
        "the export button does nothing when I click it",
        "{product} is very slow since yesterday's update",
        "notifications stopped arriving on my phone",
        "the search returns no results even for things I know exist",
        "my changes are not saving and the page shows a red banner",
        "the chart on the home page is blank after the update",
        "I see a blank white screen after I sign in",
    ],
    "account_access": [
        "I cannot log in to my account, it says the password is wrong",
        "I never received the password reset email",
        "my account got locked after several attempts",
        "I want to change the email address on my account",
        "the verification code does not arrive on my phone",
        "please delete my account and my personal data",
        "I lost access to my authenticator app and cannot sign in",
        "how do I add a teammate to my account",
        "my username was changed and I cannot sign in with the old one",
        "two factor login keeps asking for a code that does not work",
    ],
    "feature_request": [
        "it would be great if {product} had a dark mode",
        "can you add an option to export reports as a spreadsheet",
        "I would love a calendar view for my tasks",
        "please consider adding keyboard shortcuts",
        "we need a way to share a page with people outside our team",
        "a bulk edit option would save me a lot of time",
        "could you support more languages in the interface",
        "it would help to have a weekly summary email",
        "please add an integration with our chat tool",
        "I suggest a way to tag and filter items on the home page",
    ],
    "general_question": [
        "what are the opening hours of your support team",
        "do you offer a discount for students",
        "is there a user guide I can read to get started",
        "where can I find the terms of service",
        "do you have an office in my city",
        "how many people can use one {plan} plan",
        "is my data stored in my country",
        "what is the difference between the plans",
        "do you run any webinars or training sessions",
        "how long does it usually take to hear back from support",
    ],
}
PLANS = ["Basic", "Pro", "Team", "Starter", "Plus"]
EXTRA = [
    "I tried it on my laptop and my phone.", "This started on Monday.", "It is urgent for our team.",
    "My account is on the {plan} plan.", "I use {product} every day for work.", "I already checked the help page.",
    "I looked at the payment page too.", "", "", "",
]
TYPOS = {"account": "acount", "payment": "paymnt", "password": "pasword", "subscription": "subscripton",
         "notification": "notificaton", "invoice": "invoce", "please": "plz", "because": "becuase"}


def _typo(text, rng):
    words = text.split(" ")
    out = []
    for w in words:
        key = w.lower().strip(".,!")
        if key in TYPOS and rng.random() < 0.35:
            w = w.lower().replace(key, TYPOS[key])
        out.append(w)
    return " ".join(out)


def make_ticket(label, rng):
    core = rng.choice(CORE[label])
    parts = [rng.choice(OPENERS), core]
    if rng.random() < 0.18:  # a second, off-topic sentence makes labels harder
        other = rng.choice([l for l in LABELS if l != label])
        parts.append("Also, " + rng.choice(CORE[other]))
    parts.append(rng.choice(EXTRA))
    parts.append(rng.choice(CLOSERS))
    text = " ".join(p for p in parts if p).strip()
    text = text.format(plan=rng.choice(PLANS), product=rng.choice(PRODUCTS))
    if not text.endswith((".", "!", "?")):
        text += "."
    if rng.random() < 0.5:
        text = _typo(text, rng)
    return text


def generate(n_per_class=300, seed=7):
    rng = random.Random(seed)
    rows = []
    for label in LABELS:
        for _ in range(n_per_class):
            rows.append((make_ticket(label, rng), label))
    rng.shuffle(rows)
    return [r[0] for r in rows], [r[1] for r in rows]
