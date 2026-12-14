"""Tests for feedback_analytics.py. Run with: python -m pytest"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import feedback_analytics as fa  # noqa: E402

CFG = fa.load_config(ROOT / "config" / "settings.yaml")


@pytest.fixture(scope="module")
def cleaner():
    return fa.TextCleaner(CFG["text_rules"])


@pytest.fixture(scope="module")
def scorer():
    return fa.SentimentScorer(CFG["sentiment_lexicon"])


def test_cleaning_removes_signatures_fixes_spelling_and_drops_filler(cleaner):
    raw = "Yaar my delivry is late, pls check. Customer care did not help.\n\nThanks & Regards,\nRavi\nSent from my iPhone"
    clean = cleaner.normalise(raw)
    assert "regards" not in clean and "ravi" not in clean and "iphone" not in clean
    assert "delivery is late" in clean                       # "delivry" fixed
    assert "customer support" in clean                       # synonym mapped
    topic = cleaner.topic_words(clean)
    assert "yaar" not in topic and "please" not in topic     # filler removed for theme discovery
    assert fa.words_and_pairs("payment failed | app") == ["payment", "failed", "payment failed", "app"]


def test_order_numbers_are_masked(cleaner):
    assert cleaner.normalise("Refund for order OD123456789 pending") == "refund for order 0 pending"
    assert cleaner.normalise("took 12 days") == "took 12 days"          # short numbers are kept


def test_sentiment_handles_negation_intensifiers_and_but(scorer):
    assert scorer.score("good product") > 0
    assert scorer.score("not good") < 0                                   # negation flips
    assert 0 > scorer.score("not good") > scorer.score("bad")             # ... but less strongly than "bad"
    assert scorer.score("very good") > scorer.score("good")               # intensifier
    assert scorer.score("phone is good but delivery was terrible") < 0    # the part after "but" wins
    assert scorer.score("the parcel arrived on tuesday") == 0             # no opinion words


def test_copies_are_found_but_short_common_comments_are_not(cleaner):
    texts = pd.Series([
        "i am writing to complain that the refund for order no 0 has not been received yet please help",
        "i am writing to complain that the refund for order no 0 has not been received yet please help me",
        "very good product",
        "very good product",
        "the courier delayed my parcel again and the delivery date keeps changing every day",
    ])
    dates = pd.to_datetime(["2026-06-01", "2026-06-03", "2026-06-01", "2026-06-02", "2026-06-05"])
    settings = {"similarity": 0.9, "min_words": 8, "window_days": 31}
    copy_of = fa.find_near_duplicates(texts, pd.Series(dates), settings)
    assert list(copy_of) == [-1, 0, -1, -1, -1]
    far_apart = pd.Series(pd.to_datetime(["2026-01-01", "2026-06-03", "2026-06-01", "2026-06-02", "2026-06-05"]))
    assert fa.find_near_duplicates(texts, far_apart, settings)[1] == -1    # outside the 31-day window


def test_analyst_themes_match_whole_phrases_after_cleaning(cleaner):
    comments = pd.Series(["Paymnt failed but money debited", "Cust care never called back",
                          "The appliance was installed fine"])
    clean = comments.map(cleaner.normalise)
    themes = {"Payment failure": ["payment failed", "debited"], "Customer support": ["customer support"],
              "App problems": ["app"]}
    found = fa.match_analyst_themes(clean, themes, cleaner)
    assert found["Payment failure"].tolist() == [True, False, False]
    assert found["Customer support"].tolist() == [False, True, False]
    assert not found["App problems"].any()                    # "app" does not match inside "appliance"


def test_two_proportion_test_separates_noise_from_real_change():
    change, p = fa.two_proportion_test(50, 1000, 55, 1000)    # 5.0% -> 5.5%
    assert round(change, 1) == 0.5 and p > 0.05
    change, p = fa.two_proportion_test(50, 1000, 120, 1000)   # 5% -> 12%
    assert round(change, 1) == 7.0 and p < 0.001


def test_rating_driver_is_the_difference_in_share():
    data = pd.DataFrame({"rating": [1, 1, 2, 2, 5, 5, 5, 4]})
    members = pd.DataFrame({"Delivery": [True, True, True, False, False, False, True, False]})
    row = fa.rating_drivers(members, data, {"low_ratings": [1, 2], "high_ratings": [4, 5]}).iloc[0]
    assert row["share_in_low_ratings"] == 0.75 and row["share_in_high_ratings"] == 0.25
    assert round(row["difference_points"], 1) == 50.0


def test_bad_rows_are_reported_not_silently_dropped(tmp_path):
    path = tmp_path / "feedback.csv"
    pd.DataFrame({"comment_id": ["A", "B", "C", "D"],
                  "date": ["2026-01-05", "not known", "2026-01-07", "2026-01-08"],
                  "comment": ["Late delivery", "Refund pending", "   ", "Good phone"],
                  "rating": [1, 2, 3, 9]}).to_csv(path, index=False)
    data, issues = fa.read_feedback(path, {"id": "comment_id", "text": "comment", "date": "date", "rating": "rating"})
    assert data["comment_id"].tolist() == ["A", "D"]
    assert pd.isna(data.loc[data["comment_id"] == "D", "rating"]).all()
    reasons = dict(zip(issues["comment_id"], issues["reason"]))
    assert reasons == {"B": "Unreadable date 'not known'", "C": "Blank comment", "D": "Rating 9 is not 1-5"}


def test_end_to_end_on_the_sample_data(tmp_path):
    result = fa.main(["--topics", "9", "--output-dir", str(tmp_path), "--charts-dir", str(tmp_path)])
    sheets = pd.ExcelFile(tmp_path / "feedback_analysis.xlsx").sheet_names
    for sheet in ("Themes", "Examples", "Trend", "Rating Drivers", "Sentiment Validation", "Comment Tags"):
        assert sheet in sheets
    assert {p.name for p in tmp_path.glob("*.png")} == {"theme_volume.png", "trend.png", "rating_drivers.png"}
    assert result["data"]["is_duplicate"].sum() > 300                    # planted copies and the campaign
    assert result["truth"]["ari"] > 0.2                                  # clearly better than chance (0)
    growing = result["trend"].query("verdict == 'Growing'")["theme"].tolist()
    assert any("payment" in t.lower() or "app" in t.lower() for t in growing)   # the planted growth is found
    assert result["validation"]["clear_accuracy"] > 0.75
