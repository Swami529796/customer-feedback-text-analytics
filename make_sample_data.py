"""Create the sample customer feedback file: data/feedback.csv (about 6,000 comments).

The business is a made-up online electronics store (phones, laptops, TVs, home
appliances, accessories). Comments arrive from three channels over 12 months
(December 2025 to November 2026): post-purchase surveys, support tickets and
app-store reviews. Support tickets carry no star rating.

Every comment is built from short phrases around 9 underlying themes with known
proportions, so the discovered themes can be checked against the truth:

    delivery_delay 18%, product_quality 13%, refund_return 12%, customer_support 10%,
    damaged_item 8%, pricing_offers 7%, installation 6%, app_payment 6% -> 22%,
    praise 20%

Patterns and problems planted on purpose:
    - app_payment (payment failures and app crashes after an update) grows sharply
      in the last 3 months (September to November 2026)
    - ratings depend on the theme: praise is mostly 4-5 stars, complaints mostly 1-2
    - typos ("delivry", "recieved", dropped letters) in about 15% of comments
    - Hinglish / Indian-English filler ("yaar", "bhai", "pls do the needful") in about 15%
    - email signatures and greetings ("Sent from my iPhone", "Regards, Ravi") in about 10%
    - mixed comments that mention a second theme ("... but delivery was late") in about 12%
    - sarcasm ("Wow, superb service. 9 days and still no delivery.") in about 3% of complaints
    - copy-pasted duplicates (about 4%) and one templated refund campaign in June 2026
      (about 80 near-identical comments) that should not be counted as a real spike
    - varied wording: optional context sentences ("Bought this for my mother.") and word swaps
      ("very" / "really", "received" / "got"), because real customers rarely write identical text
    - a few broken rows: blank comments, unreadable dates and impossible ratings

The true theme and the planted noise of each comment are saved in the columns
`true_theme` and `noise`, so the analysis can report honestly how well it did.
The analysis itself never uses these columns to find themes.

Usage:
    python make_sample_data.py
    python make_sample_data.py --rows 6000 --seed 42 --output data/feedback.csv

Author : Swaminathan Narayanan
Repo   : https://github.com/Swami529796/customer-feedback-text-analytics
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent

ITEMS = ["phone", "laptop", "earphones", "smart watch", "TV", "mixer grinder", "charger", "power bank",
         "refrigerator", "washing machine", "tablet", "bluetooth speaker", "trimmer", "monitor"]
BIG_ITEMS = ["TV", "washing machine", "AC", "refrigerator", "water purifier", "chimney", "geyser"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "the 5th", "Diwali"]
NAMES = ["Ravi", "Priya", "Arjun", "Meena", "Karthik", "Sneha", "Vikram", "Anjali", "Suresh", "Divya", "Rahul", "Lakshmi"]

# Each theme: core sentences (one is always used), optional detail sentences, optional closers.
THEMES = {
    "delivery_delay": {
        "core": [
            "Order was supposed to arrive on {day} but came after {n} days.",
            "Delivery is very late, still waiting for my {item}.",
            "My {item} is not delivered yet, tracking shows the same status for {n} days.",
            "Courier delayed the delivery again and the expected date keeps changing.",
            "Late delivery. Took {n} days instead of the promised 2 days.",
            "Delivery boy did not come on the promised date.",
            "Shipment stuck at the hub for a week with no update on delivery.",
            "Delivery date was postponed {k} times for my {item}.",
            "Ordered a {item} for a birthday and it reached {n} days late.",
        ],
        "detail": ["Tracking link shows nothing.", "Nobody informed me about the delay.",
                   "The courier partner is very slow.", "Out for delivery since {n} days.",
                   "I had taken leave to receive it."],
        "fragment": ["delivery was late", "the delivery got delayed by {n} days", "it took {n} days to arrive"],
        "sarcasm": ["Wow, superb service. {n} days and still no delivery.",
                    "Great job, my {item} reached only {n} days late. Fantastic tracking too."],
    },
    "damaged_item": {
        "core": [
            "The {item} arrived damaged and the box was crushed.",
            "Received a broken {item}, the body was cracked right out of the box.",
            "Packaging was poor and the {item} had scratches and dents.",
            "The box was open and the {item} was damaged in transit.",
            "Product came with a cracked body because of very poor packing.",
            "Got a used looking {item} with scratches and the seal was broken.",
            "Outer box was torn and the {item} inside was dented.",
        ],
        "detail": ["I have photos of the damaged box.", "No bubble wrap at all.",
                   "Delivery agent refused to wait for open box check.", "Raised a replacement request."],
        "fragment": ["the box was damaged", "it came with scratches", "packaging was poor"],
        "sarcasm": ["Great packing, the {item} came in two pieces. Thanks a lot!"],
    },
    "refund_return": {
        "core": [
            "Refund not received even after {n} days of return pickup.",
            "Return request rejected without any reason.",
            "Still waiting for my refund of Rs {amt}.",
            "Pickup for the return was cancelled {k} times and the refund is pending.",
            "Money not credited back to my account after the return.",
            "Return window is too short and the refund process is very slow.",
            "Refund amount was less than what I paid, Rs {amt} deducted.",
            "Returned the {item} {n} days ago but refund still shows processing.",
        ],
        "detail": ["Bank says nothing received from your side.", "Refund status not updated.",
                   "I want my money back.", "Return pickup agent never came."],
        "fragment": ["refund is still pending", "the return pickup was cancelled", "refund took {n} days"],
        "sarcasm": ["Excellent refund process, only {n} days and still waiting. Amazing."],
    },
    "customer_support": {
        "core": [
            "Customer care is useless, nobody picks up the call.",
            "Called customer care {k} times, every time a new agent and no resolution.",
            "Chat support closed my ticket without solving the issue.",
            "Support executive was rude and disconnected the call.",
            "No response to my emails for {n} days.",
            "The agent kept me on hold for {m} minutes.",
            "Escalated the complaint but still no callback from customer service.",
            "Customer service keeps giving the same scripted reply.",
        ],
        "detail": ["Ticket number given but no update.", "They promised a callback in 24 hours.",
                   "Had to explain the issue again every time.", "Very poor communication."],
        "fragment": ["customer care did not help", "support never called back", "the agent was rude"],
        "sarcasm": ["Amazing customer care, nobody answers the phone. Loved it."],
    },
    "product_quality": {
        "core": [
            "The {item} stopped working within {n} days.",
            "Battery drains very fast and the phone heats up.",
            "Poor build quality, the {item} feels cheap.",
            "Sound quality is bad and the {item} keeps disconnecting.",
            "Laptop hangs and is very slow after a week of use.",
            "Defective {item}, it does not switch on.",
            "The charger is not working properly and charging is very slow.",
            "Display has a green line after {n} days of use.",
        ],
        "detail": ["Expected better from this brand.", "Quality is not as shown in the pictures.",
                   "Need a replacement urgently.", "Warranty claim is a headache."],
        "fragment": ["battery drains fast", "the quality is poor", "it heats up a lot"],
        "sarcasm": ["Brilliant quality, the {item} died in just {n} days. Wonderful."],
    },
    "app_payment": {
        "core": [
            "Payment failed but money was debited from my account.",
            "App crashes every time I go to checkout after the latest update.",
            "UPI payment failed {k} times, amount deducted but order not placed.",
            "Cannot login to the app after the update, OTP not coming.",
            "App is very slow and the cart keeps getting empty.",
            "Card payment declined at checkout though the card works everywhere else.",
            "After the update the app shows an error on the payment page.",
            "Money got debited twice for one order because the payment page froze.",
        ],
        "detail": ["Tried on wifi and mobile data.", "Reinstalled the app, same problem.",
                   "Bank says the transaction is successful on their side.", "Please fix the app update."],
        "fragment": ["the app crashed at payment", "payment failed once", "the app is buggy after the update"],
        "sarcasm": ["Brilliant app, crashes every time I pay. Well done."],
    },
    "pricing_offers": {
        "core": [
            "Price increased right after I added the {item} to the cart.",
            "Coupon code not applied at checkout.",
            "Prices are higher than other sites for the same {item}.",
            "Cashback promised in the offer was never credited.",
            "Bank offer discount was not given on my order.",
            "Exchange offer value was reduced at the time of pickup.",
            "Sale price was a fake discount, MRP was increased first.",
        ],
        "detail": ["Feels like cheating customers.", "Saw a lower price the next day.",
                   "Terms and conditions not clear.", "Expected a better deal during the sale."],
        "fragment": ["the coupon did not apply", "the price went up", "cashback was not credited"],
        "sarcasm": ["Lovely sale, the price went up by Rs {amt}. Great offer."],
    },
    "installation": {
        "core": [
            "Technician did not come for installation of my {big}.",
            "Installation was scheduled for {day} but nobody turned up.",
            "Demo and installation still pending after {n} days.",
            "Installation guy asked for extra money for the stand.",
            "Technician visit was rescheduled {k} times and the {big} is still not installed.",
            "Installation was done badly and the {big} is making a loud noise.",
        ],
        "detail": ["Kept calling the service centre.", "Had to install it through a local technician.",
                   "The {big} is lying in the box.", "Installation charges were not mentioned."],
        "fragment": ["installation got delayed", "the technician came late", "the demo is still pending"],
        "sarcasm": ["Super fast installation, just {n} days and the {big} is still in the box."],
    },
    "praise": {
        "core": [
            "Very good product, value for money.",
            "Fast delivery and the {item} works perfectly.",
            "Excellent quality, happy with the purchase.",
            "Delivered before time and the packaging was very good.",
            "Great experience, will buy again.",
            "Superb {item}, battery life is amazing.",
            "Nice product at a good price, thanks.",
            "Smooth shopping experience, easy return and quick refund.",
            "Customer support resolved my issue quickly, very helpful.",
            "Loved the {item}, works as described.",
            "Best price for this {item} and genuine product.",
        ],
        "detail": ["Recommended to my friends.", "Five stars from me.", "Keep it up.",
                   "Will order again during the next sale.", "Thank you team."],
        "fragment": ["the product itself is good", "the quality is nice", "the price was good"],
        "sarcasm": [],
    },
}
SHARES = {"delivery_delay": 0.18, "product_quality": 0.13, "refund_return": 0.12, "customer_support": 0.10,
          "damaged_item": 0.08, "pricing_offers": 0.07, "installation": 0.06, "app_payment": 0.06, "praise": 0.20}
GROWTH = {9: 0.13, 10: 0.18, 11: 0.22}        # app_payment share in the last 3 month indexes (0 = Dec 2025)
CLOSERS = ["Very disappointed.", "Please look into this.", "Not happy.", "Worst experience.",
           "Will not order again.", "Fix this asap.", "Totally unacceptable.", "Expected better."]
RATINGS = {  # probability of 1..5 stars
    "complaint": [0.45, 0.30, 0.15, 0.07, 0.03],
    "pricing_offers": [0.20, 0.30, 0.30, 0.15, 0.05],
    "installation": [0.35, 0.30, 0.20, 0.10, 0.05],
    "praise": [0.01, 0.02, 0.07, 0.35, 0.55],
}
MISSPELL = {"delivery": "delivry", "received": "recieved", "refund": "refnd", "product": "prodcut",
            "please": "pls", "customer": "costumer", "payment": "paymnt", "installation": "instalation",
            "technician": "technicion", "damaged": "damged", "quality": "qualty", "battery": "batery"}
FILLERS_START = ["Yaar ", "Bhai ", "Sir, ", "Hello team, ", "Dear sir/madam, "]
FILLERS_END = [" Pls do the needful.", " Kindly do the needful.", " Very very bad yaar.", " Only this I want to say.",
               " Pls check na.", " Thanks ji."]
SIGNATURES = ["\n\nSent from my iPhone", "\n\nRegards,\n{name}", "\n\nThanks & Regards,\n{name}",
              "\n-- Sent from my Mi phone", "\n\nThanks and regards {name}"]
# Real customers phrase the same complaint in many ways: an optional context sentence and small
# word swaps keep different customers from writing word-identical comments.
CONTEXT = ["Ordered a {item} last week.", "Bought this for my {rel}.", "I have been a regular customer for {k} years.",
           "This was my first order.", "Order placed on {day}.", "Second time this is happening with me.",
           "Purchased during the festive sale.", "Gifted it to my {rel}.", "Ordered for office use.",
           "Ordered on {day} morning.", "My {rel} ordered this for me."]
RELATIONS = ["mother", "father", "wife", "husband", "son", "daughter", "brother", "sister", "friend"]
VARIANTS = {"very": ["really", "so", "extremely", "very"], "still": ["still", "even now"], "is": ["is", "was"],
            "my": ["my", "our"], "poor": ["poor", "bad", "pathetic"], "nobody": ["nobody", "no one"],
            "received": ["received", "got"], "again": ["again", "once more"], "box": ["box", "carton"],
            "customer care": ["customer care", "customer service", "cust care"], "product": ["product", "item"],
            "quick": ["quick", "fast"], "good": ["good", "nice", "decent"], "great": ["great", "wonderful"],
            "amazing": ["amazing", "awesome"], "agent": ["agent", "executive"], "issue": ["issue", "problem"],
            "keeps": ["keeps", "kept"], "promised": ["promised", "committed"], "money": ["money", "amount"],
            "days": ["days", "days now"],
            "not": ["not", "not", "never"], "every time": ["every time", "each time", "always"],
            "useless": ["useless", "hopeless", "worthless"], "call": ["call", "phone"], "shows": ["shows", "says"],
            "status": ["status", "message"], "courier": ["courier", "courier company", "delivery partner"],
            "expected date": ["expected date", "delivery date", "ETA"], "changing": ["changing", "moving"],
            "smooth": ["smooth", "hassle free"], "shopping experience": ["shopping experience", "buying experience"],
            "easy": ["easy", "simple"], "slow": ["slow", "sluggish", "laggy"], "cart": ["cart", "basket"],
            "transaction": ["transaction", "payment"], "successful": ["successful", "done"],
            "Cannot": ["Cannot", "Unable to", "Can't"], "coming": ["coming", "arriving"],
            "loud noise": ["loud noise", "strange sound", "lot of vibration"], "processing": ["processing", "in process"],
            "never came": ["never came", "did not turn up"], "photos": ["photos", "pictures", "a video"],
            "late": ["late", "delayed"], "stopped working": ["stopped working", "died", "went dead"],
            "heats up": ["heats up", "gets hot", "overheats"], "cheap": ["cheap", "flimsy"],
            "reply": ["reply", "answer", "response"], "callback": ["callback", "call back", "return call"],
            "rude": ["rude", "arrogant"], "minutes": ["minutes", "mins"], "price": ["price", "rate"],
            "higher": ["higher", "more"], "sites": ["sites", "websites", "shops"],
            "coupon code": ["coupon code", "coupon", "promo code"], "credited": ["credited", "given"],
            "happy": ["happy", "satisfied", "pleased"], "excellent": ["excellent", "superb", "top"],
            "works perfectly": ["works perfectly", "is working fine", "works great"],
            "value for money": ["value for money", "worth the price", "paisa vasool"],
            "Delivery boy": ["Delivery boy", "Delivery guy", "Courier person"], "week": ["week", "few days"],
            "scratches": ["scratches", "marks"], "dents": ["dents", "dent marks"], "torn": ["torn", "ripped"],
            "Return window": ["Return window", "Return period"], "rejected": ["rejected", "declined"],
            "Technician": ["Technician", "Service engineer", "Installation person"], "scheduled": ["scheduled", "booked"],
            "fake": ["fake", "false"], "Battery": ["Battery", "Charge"], "fast": ["fast", "quickly"]}
CAMPAIGN = ("I am writing to complain that the refund for order no {order} has not been received yet. "
            "This is unacceptable. I request you to refund the full amount immediately or I will approach "
            "the consumer forum.")


def fill(text: str, rng: np.random.Generator) -> str:
    """Put random values into the {slots} of a phrase."""
    return text.format(item=rng.choice(ITEMS), big=rng.choice(BIG_ITEMS), day=rng.choice(DAYS),
                       n=int(rng.integers(3, 21)), k=int(rng.integers(2, 6)), m=int(rng.integers(20, 75)),
                       amt=int(rng.integers(3, 90)) * 100, name=rng.choice(NAMES), rel=rng.choice(RELATIONS))


def add_typos(text: str, rng: np.random.Generator) -> str:
    """Common misspellings, plus one dropped letter in a longer word."""
    for right, wrong in MISSPELL.items():
        if right in text and rng.random() < 0.6:
            text = text.replace(right, wrong, 1)
    words = text.split(" ")
    long_words = [i for i, w in enumerate(words) if len(w) > 6 and w.isalpha()]
    if long_words and rng.random() < 0.7:
        i = int(rng.choice(long_words))
        cut = int(rng.integers(1, len(words[i]) - 1))
        words[i] = words[i][:cut] + words[i][cut + 1:]
    return " ".join(words)


def make_comment(theme: str, rng: np.random.Generator) -> tuple[str, int, list[str]]:
    """One comment of a given true theme: (text, rating, planted noise labels)."""
    spec, noise = THEMES[theme], []
    complaint = theme != "praise"
    if complaint and spec["sarcasm"] and rng.random() < 0.03:
        text, noise = fill(rng.choice(spec["sarcasm"]), rng), ["sarcasm"]
    else:
        parts = [fill(rng.choice(spec["core"]), rng)]
        if rng.random() < 0.45:
            parts.append(fill(rng.choice(spec["detail"]), rng))
        if complaint and rng.random() < 0.35:
            parts.append(rng.choice(CLOSERS))
        if rng.random() < 0.4:
            parts.insert(0, fill(rng.choice(CONTEXT), rng))
        text = " ".join(parts)
        for word, options in VARIANTS.items():           # whole words only, one swap per word
            text = re.sub(rf"\b{word}\b", lambda _: str(rng.choice(options)), text, count=1)
    group = theme if theme in RATINGS else "complaint"
    rating = int(rng.choice([1, 2, 3, 4, 5], p=RATINGS[group]))

    if not noise and rng.random() < 0.12:                    # mixed comment with a second theme
        other = rng.choice([t for t in THEMES if t != theme])
        fragment = fill(rng.choice(THEMES[other]["fragment"]), rng)
        if other == "praise":
            text = f"{fragment.capitalize()} but {text[0].lower()}{text[1:]}"
            rating = min(5, rating + 1)
        else:
            text = f"{text[:-1]} but {fragment}." if complaint is False else f"{text} Also {fragment}."
            rating = max(1, rating - 1) if not complaint else rating
        noise.append("mixed")
    if rng.random() < 0.15:
        text = add_typos(text, rng)
        noise.append("typo")
    if rng.random() < 0.15:
        text = (rng.choice(FILLERS_START) + text[0].lower() + text[1:]) if rng.random() < 0.5 else text + rng.choice(FILLERS_END)
        noise.append("filler")
    if rng.random() < 0.10:
        text += fill(rng.choice(SIGNATURES), rng)
        noise.append("signature")
    return text, rating, noise


def build(rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    months = pd.date_range("2025-12-01", periods=12, freq="MS")
    weights = np.linspace(0.9, 1.1, 12)                        # volume grows slowly over the year
    per_month = np.round(rows * 0.95 * weights / weights.sum()).astype(int)
    themes = list(SHARES)
    records = []
    for m, (start, count) in enumerate(zip(months, per_month)):
        shares = dict(SHARES)
        if m in GROWTH:                                        # app_payment grows, the rest shrink in proportion
            rest = 1 - shares["app_payment"]
            shares = {t: (GROWTH[m] if t == "app_payment" else s * (1 - GROWTH[m]) / rest) for t, s in shares.items()}
        p = np.array([shares[t] for t in themes])
        days = start.days_in_month
        for _ in range(count):
            theme = rng.choice(themes, p=p / p.sum())
            text, rating, noise = make_comment(theme, rng)
            records.append({"date": start + pd.DateOffset(days=int(rng.integers(0, days))),
                            "comment": text, "rating": rating, "true_theme": theme, "noise": ",".join(noise)})
    frame = pd.DataFrame(records)

    # copy-pasted duplicates: the same text again a few days later
    copies = frame.sample(int(rows * 0.04), random_state=seed).copy()
    copies["date"] = copies["date"] + pd.to_timedelta(rng.integers(0, 6, len(copies)), unit="D")
    copies["noise"] = copies["noise"].str.cat(["duplicate"] * len(copies), sep=",").str.strip(",")
    # one templated campaign: about 80 near-identical refund complaints in June 2026
    campaign = pd.DataFrame({
        "date": pd.Timestamp("2026-06-08") + pd.to_timedelta(rng.integers(0, 10, 80), unit="D"),
        "comment": [CAMPAIGN.format(order=f"OD{rng.integers(10**8, 10**9)}") for _ in range(80)],
        "rating": 1, "true_theme": "refund_return", "noise": "campaign"})
    frame = pd.concat([frame, copies, campaign], ignore_index=True)

    n = len(frame)
    frame["channel"] = rng.choice(["Survey", "Support ticket", "App review"], n, p=[0.45, 0.30, 0.25])
    frame.loc[frame["true_theme"] == "app_payment", "channel"] = rng.choice(
        ["Survey", "Support ticket", "App review"], (frame["true_theme"] == "app_payment").sum(), p=[0.2, 0.3, 0.5])
    frame["region"] = rng.choice(["North", "South", "East", "West"], n, p=[0.3, 0.3, 0.15, 0.25])
    frame["product"] = rng.choice(["Mobiles", "Laptops", "TV & Audio", "Home Appliances", "Accessories"], n,
                                  p=[0.32, 0.18, 0.18, 0.17, 0.15])
    frame.loc[frame["true_theme"] == "installation", "product"] = rng.choice(
        ["TV & Audio", "Home Appliances"], (frame["true_theme"] == "installation").sum())
    frame["rating"] = frame["rating"].astype("Int64")
    frame.loc[frame["channel"] == "Support ticket", "rating"] = pd.NA      # tickets have no star rating

    frame = frame.sort_values("date", kind="stable").reset_index(drop=True)
    frame["date"] = frame["date"].dt.strftime("%Y-%m-%d")
    frame["rating"] = frame["rating"].astype(object)

    # a few broken rows, reported (not silently dropped) by the analysis
    bad = rng.choice(n, 15, replace=False)
    frame.loc[bad[:6], "comment"] = ["", "   ", "", "-", "", "  "]
    frame.loc[bad[:6], "noise"] = "blank"
    frame.loc[bad[6:10], "date"] = ["31/02/2026", "not known", "2026-13-05", ""]
    frame.loc[bad[6:10], "noise"] = "bad date"
    frame.loc[bad[10:15], "rating"] = [0, 7, 9, 0, 6]
    frame.loc[bad[10:15], "noise"] = "bad rating"

    frame.insert(0, "comment_id", [f"FB-{i:05d}" for i in range(1, n + 1)])
    return frame[["comment_id", "date", "comment", "rating", "channel", "region", "product", "true_theme", "noise"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the sample customer feedback file.")
    parser.add_argument("--rows", type=int, default=6000, help="approximate number of comments")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=HERE / "data" / "feedback.csv")
    args = parser.parse_args()
    frame = build(args.rows, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"Saved {len(frame):,} comments to {args.output}")
    print(frame["true_theme"].value_counts().to_string())


if __name__ == "__main__":
    main()
