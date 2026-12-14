"""Customer Feedback Text Analytics: turn a pile of free-text comments into counted, trended themes.

    Clean      lower-case, strip signatures and greetings, fix common misspellings, map synonyms,
               drop Indian-English / Hinglish filler words (all rules in config/text_rules.yaml)
    De-dup     find copy-pasted and templated comments so repeats do not inflate a theme
    Discover   TF-IDF (single words and word pairs) + NMF topic model; the number of themes is
               chosen over a small range by stability (do the same themes come back on random
               80% samples?), with a coherence score reported alongside (config/settings.yaml)
    Tag        analyst-defined themes from a keyword list (config/analyst_themes.yaml), applied
               alongside the discovered ones so categories stay stable month to month
    Score      a transparent word-list sentiment score with negation, intensifiers and "but"
               handling (config/sentiment_lexicon.yaml), checked against star ratings
    Report     themes by volume and sentiment, growing / shrinking themes with a significance
               check, themes that drive low ratings, segment breakdowns, example quotes;
               an Excel workbook and PNG charts

No language model and no internet: every step can be explained and re-run.

Usage:
    python feedback_analytics.py                                 # the bundled sample data
    python feedback_analytics.py --input my_comments.xlsx --text-column "Feedback" --date-column "Created"
    python feedback_analytics.py --topics 9                      # fix the number of themes
    python feedback_analytics.py --config my_settings.yaml --output-dir results

Author : Swaminathan Narayanan
Repo   : https://github.com/Swami529796/customer-feedback-text-analytics
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from rapidfuzz import fuzz, process  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.decomposition import NMF  # noqa: E402
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

HERE = Path(__file__).parent
NAVY, LIGHT, AMBER, GREY = "#1F4E78", "#9DB7D5", "#E08A00", "#595959"
UNASSIGNED = "Unassigned"


# ------------------------------------------------------------------ config and input
def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_config(path: Path, args: argparse.Namespace | None = None) -> dict:
    """Read settings.yaml and the rule files it points to; CLI options override the file."""
    cfg = load_yaml(path)
    base = path.parent.parent if path.parent.name == "config" else path.parent
    for key, file in cfg["files"].items():
        file = Path(file)
        cfg[key] = load_yaml(file if file.is_absolute() else base / file)
    if args is not None:
        for option in ("text", "date", "rating", "id"):
            value = getattr(args, f"{option}_column", None)
            if value is not None:
                cfg["columns"][option] = value or None
        if args.segments is not None:
            cfg["columns"]["segments"] = [s.strip() for s in args.segments.split(",") if s.strip()]
        if args.topics:
            cfg["topics"]["k_min"] = cfg["topics"]["k_max"] = args.topics
    return cfg


def read_feedback(path: Path, columns: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the file and return (usable rows, rejected or corrected rows with a reason)."""
    raw = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    missing = [columns[c] for c in ("text", "date") if columns.get(c) not in raw.columns]
    if missing:
        raise SystemExit(f"Column(s) {missing} not found in {path.name}. Columns present: {list(raw.columns)}. "
                         "Use --text-column / --date-column or edit config/settings.yaml.")
    frame = pd.DataFrame({
        "comment_id": raw[columns["id"]].astype(str) if columns.get("id") in raw.columns
        else [f"ROW-{i + 2}" for i in range(len(raw))],
        "comment": raw[columns["text"]].fillna("").astype(str),
        "date": pd.to_datetime(raw[columns["date"]], errors="coerce", format="mixed"),
    })
    issues = []
    blank = frame["comment"].str.replace(r"[\W_]+", "", regex=True).str.len() == 0
    issues += [(i, "Dropped", "Blank comment") for i in frame.index[blank]]
    bad_date = frame["date"].isna() & ~blank
    issues += [(i, "Dropped", f"Unreadable date '{raw.at[i, columns['date']]}'") for i in frame.index[bad_date]]

    if columns.get("rating") in raw.columns:
        rating = pd.to_numeric(raw[columns["rating"]], errors="coerce")
        bad = rating.notna() & ~rating.isin([1, 2, 3, 4, 5])
        issues += [(i, "Kept, rating ignored", f"Rating {raw.at[i, columns['rating']]} is not 1-5")
                   for i in frame.index[bad & ~blank & ~bad_date]]
        frame["rating"] = rating.where(~bad)
    else:
        frame["rating"] = np.nan
    for column in columns.get("segments") or []:
        if column in raw.columns:
            frame[column] = raw[column].fillna("(blank)").astype(str)
    for key in ("truth", "noise"):
        if columns.get(key) in raw.columns:
            frame[f"_{key}"] = raw[columns[key]].fillna("").astype(str)

    report = pd.DataFrame(issues, columns=["row", "action", "reason"])
    report.insert(1, "comment_id", frame.loc[report["row"], "comment_id"].to_numpy())
    report.insert(2, "comment", frame.loc[report["row"], "comment"].str.slice(0, 80).to_numpy())
    report["row"] = report["row"] + 2                      # spreadsheet row number (header is row 1)
    keep = frame[~blank & ~bad_date].sort_values("date", kind="stable").reset_index(drop=True)
    return keep, report.sort_values("row").reset_index(drop=True)


# ------------------------------------------------------------------ cleaning
class TextCleaner:
    """Turns raw comments into normalised text, using only the rules in text_rules.yaml."""

    def __init__(self, rules: dict):
        self.boilerplate = [re.compile(p, re.MULTILINE) for p in rules.get("boilerplate", [])]
        self.spelling = {k.lower(): v.lower() for k, v in (rules.get("spelling") or {}).items()}
        self.synonyms = sorted(((k.lower(), v.lower()) for k, v in (rules.get("synonyms") or {}).items()),
                               key=lambda kv: -len(kv[0]))
        self.fuzzy_rules = rules.get("fuzzy_spelling") or {"enabled": False}
        self.fuzzy: dict[str, str] = {}
        self.stop_words = set(ENGLISH_STOP_WORDS) | {w.lower() for w in rules.get("stop_words", [])}

    def normalise(self, text: str) -> str:
        """Lower-case, remove boilerplate and punctuation, fix spelling, map synonyms. Keeps every word."""
        text = text.lower()
        for pattern in self.boilerplate:
            text = pattern.sub(" ", text)
        text = text.replace("'", "").replace("’", "")
        text = re.sub(r"[^a-z0-9]+", " ", text)
        # reference numbers (order, ticket, phone): one placeholder, so a template that only changes
        # the order number is still seen as the same text
        text = re.sub(r"\b(?=[a-z]*\d)[a-z0-9]{6,}\b", "0", text)
        words = [self.spelling.get(w, w) for w in text.split()]
        words = [self.fuzzy.get(w, w) for w in words]
        text = " ".join(words)
        for phrase, replacement in self.synonyms:
            if phrase in text:
                text = re.sub(rf"\b{re.escape(phrase)}\b", replacement, text)
        return text

    def learn_typos(self, texts: list[str]) -> dict[str, str]:
        """Map rare words to a very similar common word in the same set of comments ("deliverd" -> "delivered")."""
        rules = self.fuzzy_rules
        if not rules.get("enabled"):
            return {}
        counts = Counter(w for t in texts for w in t.split())
        common = [w for w, c in counts.items() if c >= rules["common_word_count"] and len(w) >= rules["min_length"]]
        for word, count in counts.items():
            if count <= rules["rare_word_count"] and len(word) >= rules["min_length"] and word.isalpha():
                match = process.extractOne(word, common, scorer=fuzz.ratio, score_cutoff=rules["min_score"])
                if match:
                    self.fuzzy[word] = match[0]
        return dict(self.fuzzy)

    def topic_words(self, normalised: str) -> str:
        """Words used for theme discovery: no stop words, filler or numbers.

        A removed word leaves a "|" behind, so a word pair is only formed from words that
        really stood next to each other ("no update on delivery" gives no "update delivery").
        """
        words = [w if w not in self.stop_words and not w.isdigit() and len(w) > 1 else "|" for w in normalised.split()]
        return re.sub(r"\|( \|)*", "|", " ".join(words)).strip(" |")


def words_and_pairs(topic_text: str) -> list[str]:
    """Single words plus pairs of neighbouring words, never across a removed word."""
    terms = []
    for chunk in topic_text.split("|"):
        words = chunk.split()
        terms += words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    return terms


def word_count(topic_text: pd.Series) -> pd.Series:
    """Number of content words (the "|" markers are not counted)."""
    return topic_text.str.replace("|", " ", regex=False).str.split().str.len().fillna(0)


def find_near_duplicates(texts: pd.Series, dates: pd.Series, settings: dict) -> np.ndarray:
    """For each comment, the position of the earlier comment it copies, or -1.

    Two comments are copies when the cosine similarity of their word vectors is at
    least `similarity`, both have at least `min_words` words (short comments such as
    "good product" are naturally repeated by different people) and they are within
    `window_days` of each other. Numbers are kept, so "took 8 days" and "took 19 days"
    count as different, while a template that only changes an order number still matches.
    """
    n = len(texts)
    parent = np.arange(n)
    long_enough = np.flatnonzero(word_count(texts).to_numpy() >= settings["min_words"])
    if len(long_enough) < 2:
        return np.full(n, -1)
    vectors = TfidfVectorizer(analyzer=words_and_pairs).fit_transform(texts.iloc[long_enough])
    day = dates.iloc[long_enough].to_numpy().astype("datetime64[D]").astype(np.int64)

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for start in range(0, len(long_enough), 1000):
        block = (vectors[start:start + 1000] @ vectors.T).toarray()
        rows, cols = np.nonzero(block >= settings["similarity"])
        for r, c in zip(rows + start, cols):
            if c < r and abs(day[r] - day[c]) <= settings["window_days"]:
                a, b = root(long_enough[r]), root(long_enough[c])
                parent[max(a, b)] = min(a, b)            # the earliest comment stays the original
    roots = np.array([root(i) for i in range(n)])
    return np.where(roots == np.arange(n), -1, roots)


# ------------------------------------------------------------------ theme discovery
def npmi_coherence(binary: np.ndarray, top: list[np.ndarray]) -> float:
    """Average NPMI of each theme's top terms (1 = always appear together, 0 = no better than chance)."""
    n_docs = binary.shape[0]
    scores = []
    for terms in top:
        sub = binary[:, terms]
        together = (sub.T @ sub).toarray()
        single = np.diag(together) / n_docs
        pair_scores = []
        for i, j in combinations(range(len(terms)), 2):
            p_ij = together[i, j] / n_docs
            if p_ij == 0:
                pair_scores.append(-1.0)
            else:
                pair_scores.append(math.log(p_ij / (single[i] * single[j])) / -math.log(p_ij))
        scores.append(np.mean(pair_scores))
    return float(np.mean(scores))


def make_label(terms: list[str], size: int = 3) -> str:
    """Short label from the top terms, skipping a word already contained in a chosen word pair."""
    chosen: list[str] = []
    for term in terms:
        covered = set(" ".join(chosen).split())
        if set(term.split()) <= covered:
            continue
        chosen.append(term)
        if len(chosen) == size:
            break
    return " / ".join(chosen)


def theme_stability(matrix, k: int, reference: list[set], settings: dict) -> float:
    """Do the same themes come back when the model is refitted on random 80% samples of the comments?

    Each refit's themes are paired one-to-one with the full-data themes (best match first) and
    compared by the overlap of their top words (Jaccard: shared words / all words). 1.0 means
    identical themes every time; a number of themes that is too high or too low gives themes
    that change from sample to sample.
    """
    rng = np.random.default_rng(0)
    scores = []
    for run in range(settings.get("stability_runs", 3)):
        rows = rng.choice(matrix.shape[0], int(matrix.shape[0] * 0.8), replace=False)
        model = NMF(n_components=k, init="nndsvda", random_state=run, max_iter=500).fit(matrix[rows])
        refit = [set(np.argsort(row)[::-1][:settings["top_terms"]]) for row in model.components_]
        overlap = np.array([[len(a & b) / len(a | b) for b in refit] for a in reference])
        pair_rows, pair_cols = linear_sum_assignment(-overlap)
        scores.append(overlap[pair_rows, pair_cols].mean())
    return float(np.mean(scores))


def discover_themes(texts: pd.Series, settings: dict) -> dict:
    """TF-IDF + NMF for each number of themes in the range; keep the most stable, report coherence too."""
    vectorizer = TfidfVectorizer(analyzer=words_and_pairs, min_df=settings["min_df"], max_df=settings["max_df"],
                                 sublinear_tf=True)
    matrix = vectorizer.fit_transform(texts)
    terms = vectorizer.get_feature_names_out()
    binary = (matrix > 0).astype(np.float64).tocsc()
    # coherence uses single words only: a pair such as "payment failed" always appears with
    # "payment" and "failed", which would make every theme look coherent by construction
    single_word = np.array([" " not in t for t in terms])
    trials = []
    for k in range(settings["k_min"], settings["k_max"] + 1):
        model = NMF(n_components=k, init="nndsvda", random_state=0, max_iter=500)
        weights = model.fit_transform(matrix)
        top = [[i for i in np.argsort(row)[::-1] if single_word[i]][:settings["top_terms"]]
               for row in model.components_]
        reference = [set(np.argsort(row)[::-1][:settings["top_terms"]]) for row in model.components_]
        stability = theme_stability(matrix, k, reference, settings) if settings["k_min"] < settings["k_max"] else np.nan
        trials.append({"k": k, "stability": stability, "coherence": npmi_coherence(binary, top),
                       "reconstruction_error": model.reconstruction_err_, "model": model, "weights": weights})
    best = max(trials, key=lambda t: (np.nan_to_num(t["stability"]), t["coherence"]))
    labels, top_terms = [], []
    for row in best["model"].components_:
        ranked = [terms[i] for i in np.argsort(row)[::-1][:settings["top_terms"]]]
        label = make_label(ranked)
        while label in labels:
            label += " (2)"
        labels.append(label)
        top_terms.append(ranked)
    choice = pd.DataFrame([{k: t[k] for k in ("k", "stability", "coherence", "reconstruction_error")} for t in trials])
    choice["chosen"] = np.where(choice["k"] == best["k"], "<- chosen", "")
    return {"k": best["k"], "weights": best["weights"], "labels": labels, "top_terms": top_terms,
            "choice": choice, "vocabulary": len(terms)}


# ------------------------------------------------------------------ analyst themes
def match_analyst_themes(normalised: pd.Series, themes: dict, cleaner: TextCleaner) -> pd.DataFrame:
    """One True/False column per analyst theme; keywords get the same clean-up as the comments."""
    padded = " " + normalised + " "
    result = {}
    for name, keywords in themes.items():
        found = pd.Series(False, index=normalised.index)
        for keyword in keywords:
            found |= padded.str.contains(f" {cleaner.normalise(str(keyword))} ", regex=False)
        result[name] = found
    return pd.DataFrame(result)


# ------------------------------------------------------------------ sentiment
class SentimentScorer:
    """Word-list sentiment: phrase and word scores, negation, intensifiers and a "but" rule."""

    def __init__(self, lexicon: dict):
        self.words = {k.lower(): float(v) for k, v in lexicon["words"].items()}
        self.phrases = sorted(((tuple(k.lower().split()), float(v)) for k, v in lexicon.get("phrases", {}).items()),
                              key=lambda kv: -len(kv[0]))
        self.negators = set(lexicon.get("negators", []))
        self.window = lexicon.get("negation_window", 3)
        self.flip = lexicon.get("negation_factor", -0.75)
        self.boost = {**lexicon.get("intensifiers", {}), **lexicon.get("diminishers", {})}
        self.but_words = set(lexicon.get("but_words", ["but"]))
        self.after_but, self.before_but = lexicon.get("after_but_weight", 1.5), lexicon.get("before_but_weight", 0.5)

    def tokens(self, text: str) -> list[tuple[str, float | None]]:
        """Split into words, joining known phrases into one token with its score."""
        words, out, i = text.split(), [], 0
        while i < len(words):
            for phrase, score in self.phrases:
                if tuple(words[i:i + len(phrase)]) == phrase:
                    out.append((" ".join(phrase), score))
                    i += len(phrase)
                    break
            else:
                out.append((words[i], self.words.get(words[i])))
                i += 1
        return out

    def score(self, text: str) -> float:
        """Score from -1 (very negative) to +1 (very positive); 0 when no opinion words are found."""
        items = self.tokens(text)
        but_at = next((i for i, (w, _) in enumerate(items) if w in self.but_words), None)
        total = 0.0
        for i, (word, value) in enumerate(items):
            if value is None:
                continue
            j = i - 1
            while j >= 0 and items[j][0] in self.boost:      # "very very good" counts both
                value *= self.boost[items[j][0]]
                j -= 1
            if word.split()[0] not in self.negators and any(
                    items[k][0] in self.negators for k in range(max(0, i - self.window), i)):
                value *= self.flip
            if but_at is not None:
                value *= self.after_but if i > but_at else self.before_but
            total += value
        return total / math.sqrt(total * total + 15)       # squash to -1..+1 (same formula as VADER)

    @staticmethod
    def label(score: float, settings: dict) -> str:
        if score > settings["positive_above"]:
            return "Positive"
        return "Negative" if score < settings["negative_below"] else "Neutral"


# ------------------------------------------------------------------ insight tables
def two_proportion_test(x1: float, n1: float, x2: float, n2: float) -> tuple[float, float]:
    """Change in share (percentage points) from group 1 to group 2, and its two-sided p-value."""
    if min(n1, n2) == 0:
        return 0.0, 1.0
    p1, p2, pooled = x1 / n1, x2 / n2, (x1 + x2) / (n1 + n2)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    if se == 0:
        return 0.0, 1.0
    return (p2 - p1) * 100, float(2 * norm.sf(abs((p2 - p1) / se)))


def theme_table(members: pd.DataFrame, data: pd.DataFrame, source: str) -> pd.DataFrame:
    rows = []
    for theme in members.columns:
        part = data[members[theme]]
        rows.append({"source": source, "theme": theme, "comments": len(part),
                     "share_of_comments": len(part) / len(data),
                     "avg_sentiment": part["sentiment"].mean(),
                     "negative_share": (part["sentiment_label"] == "Negative").mean(),
                     "avg_rating": part["rating"].mean(), "rated_comments": int(part["rating"].notna().sum())})
    return pd.DataFrame(rows).sort_values("comments", ascending=False)


def trend_tables(members: pd.DataFrame, data: pd.DataFrame, settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Monthly share per theme, and a significance-checked verdict on recent change."""
    month = data["date"].dt.to_period("M")
    months = sorted(month.unique())
    totals = month.value_counts().reindex(months)
    counts = members.groupby(month).sum().reindex(months)
    monthly = counts.div(totals, axis=0)
    monthly.index = monthly.index.astype(str)
    w = settings["window_months"]
    recent, prior = months[-w:], months[-2 * w:-w]
    rows = []
    for theme in members.columns:
        x_now, n_now = counts.loc[recent, theme].sum(), totals.loc[recent].sum()
        x_before, n_before = counts.loc[prior, theme].sum(), totals.loc[prior].sum()
        change, p = two_proportion_test(x_before, n_before, x_now, n_now)
        mom_change, mom_p = two_proportion_test(counts.iloc[-2][theme], totals.iloc[-2], counts.iloc[-1][theme],
                                                totals.iloc[-1])
        significant = p < settings["p_value"] and abs(change) >= settings["min_change_points"]
        rows.append({"theme": theme, "share_prior": x_before / n_before, "share_recent": x_now / n_now,
                     "change_points": change, "p_value": p,
                     "verdict": ("Growing" if change > 0 else "Shrinking") if significant else "No clear change",
                     "last_month_change_points": mom_change, "last_month_p_value": mom_p})
    summary = pd.DataFrame(rows).sort_values("change_points", ascending=False)
    return monthly, summary


def rating_drivers(members: pd.DataFrame, data: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Theme share among low-rated comments minus share among high-rated comments."""
    low, high = data["rating"].isin(settings["low_ratings"]), data["rating"].isin(settings["high_ratings"])
    rows = []
    for theme in members.columns:
        x_low, x_high = members.loc[low, theme].sum(), members.loc[high, theme].sum()
        difference, p = two_proportion_test(x_high, high.sum(), x_low, low.sum())
        rows.append({"theme": theme, "share_in_low_ratings": x_low / max(low.sum(), 1),
                     "share_in_high_ratings": x_high / max(high.sum(), 1), "difference_points": difference,
                     "p_value": p})
    return pd.DataFrame(rows).sort_values("difference_points", ascending=False)


def segment_table(members: pd.DataFrame, data: pd.DataFrame, segments: list[str], source: str) -> pd.DataFrame:
    """Theme share within each segment value, and an index against the overall share (100 = average)."""
    overall = members.mean()
    frames = []
    for column in segments:
        share = members.groupby(data[column]).mean()
        size = data[column].value_counts()
        long = share.stack().rename("share_of_segment").reset_index()
        long.columns = ["segment_value", "theme", "share_of_segment"]
        long.insert(0, "segment", column)
        long.insert(1, "source", source)
        long["segment_comments"] = long["segment_value"].map(size)
        long["index_vs_overall"] = (long["share_of_segment"] / long["theme"].map(overall) * 100).round(0)
        frames.append(long)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def sentiment_validation(data: pd.DataFrame) -> dict:
    """Compare the word-list sentiment with the star rating (1-2 = Negative, 3 = Neutral, 4-5 = Positive)."""
    rated = data[data["rating"].notna()].copy()
    if rated.empty:
        return {"rated": 0}
    rated["rating_label"] = pd.cut(rated["rating"], [0, 2, 3, 5], labels=["Negative", "Neutral", "Positive"]).astype(str)
    order = ["Negative", "Neutral", "Positive"]
    confusion = pd.crosstab(rated["rating_label"], rated["sentiment_label"]).reindex(index=order, columns=order,
                                                                                    fill_value=0)
    clear = rated[rated["rating_label"].isin(["Negative", "Positive"]) & (rated["sentiment_label"] != "Neutral")]
    by_star = rated.groupby("rating")["sentiment"].agg(["count", "mean"]).reset_index()
    wrong = pd.concat([
        rated[rated["rating"] <= 1].nlargest(8, "sentiment").assign(problem="Positive score on a 1-star comment"),
        rated[rated["rating"] >= 5].nsmallest(8, "sentiment").assign(problem="Negative score on a 5-star comment")])
    by_noise = None
    if "_noise" in rated:
        kind = rated["_noise"].str.extract(r"(sarcasm|mixed)", expand=False).fillna("plain")
        by_noise = (rated.assign(kind=kind, correct=rated["rating_label"] == rated["sentiment_label"])
                    .groupby("kind")["correct"].agg(["count", "mean"]).reset_index()
                    .rename(columns={"mean": "accuracy"}))
    return {"rated": len(rated), "confusion": confusion,
            "accuracy": float((rated["rating_label"] == rated["sentiment_label"]).mean()),
            "clear_cases": len(clear), "clear_accuracy": float((clear["rating_label"] == clear["sentiment_label"]).mean()),
            "by_star": by_star, "wrong": wrong[["problem", "comment_id", "rating", "sentiment", "comment"]],
            "by_noise": by_noise}


def truth_check(data: pd.DataFrame) -> dict | None:
    """How well discovered themes line up with known true themes (sample data only)."""
    if "_truth" not in data:
        return None
    table = pd.crosstab(data["theme"], data["_truth"])
    purity = table.max(axis=1).sum() / table.to_numpy().sum()
    merged, split = [], []
    for theme, row in table.iterrows():
        shares = (row / row.sum()).sort_values(ascending=False)
        if theme != UNASSIGNED and shares.iloc[0] < 0.60:       # no single true theme dominates
            parts = shares[shares >= 0.10]
            merged.append(f"'{theme}' mixes " + ", ".join(f"{t} ({s:.0%})" for t, s in parts.items()))
    for truth, column in table.items():
        shares = (column / column.sum()).sort_values(ascending=False)
        big = shares[shares >= 0.20]
        if len(big) > 1:
            split.append(f"{truth} is split across " + ", ".join(f"'{t}' ({s:.0%})" for t, s in big.items()))
    return {"ari": adjusted_rand_score(data["_truth"], data["theme"]), "purity": purity, "table": table,
            "merged": merged, "split": split}


# ------------------------------------------------------------------ charts
def style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(colors=GREY)


def chart_volume(themes: pd.DataFrame, path: Path) -> None:
    data = themes[themes["theme"] != UNASSIGNED].sort_values("comments")
    cmap = LinearSegmentedColormap.from_list("sentiment", [AMBER, "#D9D9D9", NAVY])
    scale = TwoSlopeNorm(vmin=-0.8, vcenter=0, vmax=0.8)
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(data) + 1.8))
    bars = ax.barh(data["theme"], data["comments"], color=cmap(scale(data["avg_sentiment"].clip(-0.8, 0.8))))
    for bar, share, sentiment in zip(bars, data["share_of_comments"], data["avg_sentiment"]):
        ax.text(bar.get_width() + data["comments"].max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{share:.0%}  (sentiment {sentiment:+.2f})", va="center", fontsize=9, color=GREY)
    top = data.iloc[-1]
    negative = (data["avg_sentiment"] < 0).sum()
    ax.set_title(f"'{top['theme']}' is the biggest theme ({top['share_of_comments']:.0%});\n"
                 f"{negative} of {len(data)} themes are negative on average", loc="left", fontsize=12, color="black")
    ax.set_xlabel("Unique comments (copies removed)", color=GREY)
    ax.set_xlim(0, data["comments"].max() * 1.35)
    bar_colours = plt.cm.ScalarMappable(norm=scale, cmap=cmap)
    cbar = fig.colorbar(bar_colours, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Average sentiment (-1 negative, +1 positive)", color=GREY, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_trend(monthly: pd.DataFrame, summary: pd.DataFrame, theme: str, window: int, path: Path) -> None:
    row = summary.set_index("theme").loc[theme]
    series = monthly[theme] * 100
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axvspan(len(series) - window - 0.5, len(series) - 0.5, color=LIGHT, alpha=0.35, lw=0)
    ax.plot(range(len(series)), series.to_numpy(), color=NAVY, marker="o", lw=2)
    ax.plot(range(len(series) - window, len(series)), series.to_numpy()[-window:], color=AMBER, marker="o", lw=2.5)
    ax.set_xticks(range(len(series)))
    ax.set_xticklabels([pd.Period(m).strftime("%b\n%Y") for m in series.index], fontsize=8)
    ax.set_ylabel("Share of the month's comments (%)", color=GREY)
    ax.set_ylim(0, series.max() * 1.2)
    verdict = "a significant rise" if row["verdict"] == "Growing" else "not a significant change"
    ax.set_title(f"'{theme}' went from {row['share_prior']:.0%} to {row['share_recent']:.0%} of comments "
                 f"in the last {window} months\n({verdict}, p = {row['p_value']:.1g})", loc="left", fontsize=12)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def chart_drivers(drivers: pd.DataFrame, path: Path) -> None:
    data = drivers[drivers["theme"] != UNASSIGNED].sort_values("difference_points")
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(data) + 1.8))
    colours = [AMBER if d > 0 else NAVY for d in data["difference_points"]]
    ax.barh(data["theme"], data["difference_points"], color=colours)
    ax.axvline(0, color=GREY, lw=0.8)
    span = data["difference_points"].abs().max()
    for y, d in enumerate(data["difference_points"]):
        ax.text(d + (span * 0.02 if d >= 0 else -span * 0.02), y, f"{d:+.1f}", va="center",
                ha="left" if d >= 0 else "right", fontsize=9, color=GREY)
    ax.set_xlim(-span * 1.25, span * 1.25)
    top = data.iloc[-1]
    ax.set_title(f"'{top['theme']}' is the strongest driver of 1-2 star ratings\n"
                 f"({top['share_in_low_ratings']:.0%} of low ratings vs {top['share_in_high_ratings']:.0%} of 4-5 star)",
                 loc="left", fontsize=12)
    ax.set_xlabel("Share in 1-2 star comments minus share in 4-5 star comments (percentage points)", color=GREY)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ workbook
def write_workbook(sheets: dict[str, pd.DataFrame], path: Path) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill

    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            for cell in sheet[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill("solid", fgColor=NAVY[1:])
                cell.alignment = Alignment(wrap_text=True, vertical="top")
            sheet.freeze_panes = "A2"
            for i, column in enumerate(frame.columns, start=1):
                letter = sheet.cell(row=1, column=i).column_letter
                wide = str(column) in ("comment", "example", "top_terms", "note")
                sheet.column_dimensions[letter].width = 70 if wide else min(max(len(str(column)) + 2, 12), 40)
                fmt = ("0.0%" if "share" in str(column) or str(column) in ("accuracy",) else
                       "0.000" if str(column) in ("avg_sentiment", "sentiment", "coherence", "p_value", "theme_weight",
                                                  "last_month_p_value") else
                       "0.0" if "points" in str(column) or str(column) == "avg_rating" else None)
                if fmt:
                    for cell in sheet[letter][1:]:
                        cell.number_format = fmt


# ------------------------------------------------------------------ pipeline
def analyse(input_path: Path, cfg: dict) -> dict:
    started = time.perf_counter()
    columns = cfg["columns"]
    data, issues = read_feedback(input_path, columns)
    segments = [c for c in columns.get("segments") or [] if c in data]

    cleaner = TextCleaner(cfg["text_rules"])
    first_pass = data["comment"].map(cleaner.normalise)
    typo_map = cleaner.learn_typos(first_pass.tolist())
    data["clean_text"] = data["comment"].map(cleaner.normalise)
    data["topic_text"] = data["clean_text"].map(cleaner.topic_words)

    copy_of = find_near_duplicates(data["clean_text"], data["date"], cfg["duplicates"])
    data["is_duplicate"] = copy_of >= 0
    data["duplicate_of"] = np.where(copy_of >= 0, data["comment_id"].to_numpy()[np.maximum(copy_of, 0)], "")

    scorer = SentimentScorer(cfg["sentiment_lexicon"])
    data["sentiment"] = data["clean_text"].map(scorer.score).round(3)
    data["sentiment_label"] = data["sentiment"].map(lambda s: scorer.label(s, cfg["sentiment"]))

    unique = data[~data["is_duplicate"]].copy()
    found = discover_themes(unique["topic_text"], cfg["topics"])
    weights = found["weights"]
    best = weights.argmax(axis=1)
    has_topic = weights.max(axis=1) > 1e-6
    unique["theme"] = np.where(has_topic, np.array(found["labels"])[best], UNASSIGNED)
    unique["theme_weight"] = weights.max(axis=1).round(4)
    discovered = pd.get_dummies(unique["theme"]).astype(bool)
    analyst = match_analyst_themes(unique["clean_text"], cfg["analyst_themes"], cleaner)

    # tables
    themes = theme_table(discovered, unique, "Discovered")
    terms = dict(zip(found["labels"], found["top_terms"]))
    themes.insert(2, "top_terms", themes["theme"].map(lambda t: ", ".join(terms.get(t, []))))
    analyst_table = theme_table(analyst, unique, "Analyst")
    analyst_table.insert(2, "top_terms", analyst_table["theme"].map(lambda t: ", ".join(cfg["analyst_themes"][t])))
    analyst_table["top_terms"] = "keywords: " + analyst_table["top_terms"]
    examples = []
    for t, label in enumerate(found["labels"]):
        pool = unique[unique["theme"] == label].assign(w=weights[unique["theme"] == label, t])
        pool = pool.sort_values("w", ascending=False).drop_duplicates("clean_text").head(cfg["topics"]["examples"])
        examples += [{"source": "Discovered", "theme": label, "rank": r + 1, "theme_weight": row.w,
                      "comment_id": row.comment_id, "rating": row.rating, "sentiment": row.sentiment,
                      "comment": row.comment.strip()} for r, row in enumerate(pool.itertuples())]
    for name in analyst.columns:
        hits = sum(unique["clean_text"].str.contains(cleaner.normalise(k), regex=False).astype(int)
                   for k in cfg["analyst_themes"][name])
        pool = unique[analyst[name]].assign(w=hits[analyst[name]]).sort_values(["w", "date"], ascending=[False, True])
        pool = pool.drop_duplicates("clean_text").head(cfg["topics"]["examples"])
        examples += [{"source": "Analyst", "theme": name, "rank": r + 1, "theme_weight": row.w,
                      "comment_id": row.comment_id, "rating": row.rating, "sentiment": row.sentiment,
                      "comment": row.comment.strip()} for r, row in enumerate(pool.itertuples())]

    both = pd.concat([discovered, analyst.add_prefix("[A] ")], axis=1)
    monthly, trend = trend_tables(both, unique, cfg["trend"])
    drivers = rating_drivers(both, unique, cfg["drivers"])
    segment = pd.concat([segment_table(discovered, unique, segments, "Discovered"),
                         segment_table(analyst, unique, segments, "Analyst")], ignore_index=True)
    validation = sentiment_validation(unique)
    truth = truth_check(unique)

    # tag every comment, copies inherit the themes of their original
    unique["analyst_themes"] = analyst.apply(lambda r: "; ".join(r.index[r]), axis=1)
    tags = data.merge(unique[["comment_id", "theme", "theme_weight", "analyst_themes"]], on="comment_id", how="left")
    original = tags.set_index("comment_id")[["theme", "analyst_themes"]]
    copies = tags["is_duplicate"]
    tags.loc[copies, "theme"] = tags.loc[copies, "duplicate_of"].map(original["theme"]).to_numpy()
    tags.loc[copies, "analyst_themes"] = tags.loc[copies, "duplicate_of"].map(original["analyst_themes"]).to_numpy()

    return {"data": data, "unique": unique, "issues": issues, "typo_map": typo_map, "found": found,
            "themes": themes, "analyst": analyst_table, "examples": pd.DataFrame(examples), "monthly": monthly,
            "trend": trend, "drivers": drivers, "segments": segment, "validation": validation, "truth": truth,
            "tags": tags, "segment_columns": segments, "seconds": time.perf_counter() - started}


def fastest_growing_complaint(result: dict) -> str:
    """The discovered, negative-on-average theme with the biggest rise in the recent window."""
    negative = set(result["themes"].loc[result["themes"]["avg_sentiment"] < 0, "theme"]) - {UNASSIGNED}
    trend = result["trend"][result["trend"]["theme"].isin(negative)]
    growing = trend[trend["verdict"] == "Growing"]
    return (growing if len(growing) else trend).iloc[0]["theme"]


def build_sheets(result: dict) -> dict[str, pd.DataFrame]:
    v, truth = result["validation"], result["truth"]
    data = result["data"]
    summary = [("Comments read", len(data) + int((result["issues"]["action"] == "Dropped").sum())),
               ("Dropped (see Input Issues)", int((result["issues"]["action"] == "Dropped").sum())),
               ("Comments analysed", len(data)),
               ("Copies / templated repeats found", int(data["is_duplicate"].sum())),
               ("Unique comments", len(result["unique"])),
               ("Typo corrections learned", len(result["typo_map"])),
               ("Themes discovered", result["found"]["k"]),
               ("Sentiment accuracy vs stars (3 classes)", round(v.get("accuracy", float("nan")), 3))]
    if truth:
        summary += [("Adjusted Rand index vs true themes", round(truth["ari"], 3)),
                    ("Purity vs true themes", round(truth["purity"], 3))]
    sheets = {"Summary": pd.DataFrame(summary, columns=["measure", "value"]),
              "Themes": pd.concat([result["themes"], result["analyst"]], ignore_index=True),
              "Examples": result["examples"],
              "Trend": result["trend"],
              "Monthly Share": result["monthly"].reset_index().rename(columns={"index": "month", "date": "month"}),
              "Rating Drivers": result["drivers"],
              "Segments": result["segments"],
              "Theme Choice": result["found"]["choice"]}
    if v.get("rated"):
        confusion = v["confusion"].reset_index().rename(columns={"rating_label": "stars say \\ words say"})
        blocks = [confusion, pd.DataFrame([{}]),
                  pd.DataFrame([{"stars say \\ words say": "Accuracy (3 classes)", "Negative": v["accuracy"]},
                                {"stars say \\ words say": "Accuracy on clear cases", "Negative": v["clear_accuracy"]}])]
        sheets["Sentiment Validation"] = pd.concat(blocks, ignore_index=True)
        sheets["Sentiment Misses"] = v["wrong"]
    if truth:
        sheets["Truth Check"] = truth["table"].reset_index()
    tag_columns = ["comment_id", "date", "comment", "rating", *result["segment_columns"], "clean_text", "theme",
                   "theme_weight", "analyst_themes", "sentiment", "sentiment_label", "is_duplicate", "duplicate_of"]
    sheets["Comment Tags"] = result["tags"][tag_columns].assign(date=lambda f: f["date"].dt.date)
    sheets["Input Issues"] = result["issues"]
    return sheets


def print_report(result: dict, window: int) -> None:
    pct = lambda x: f"{x:.1%}"  # noqa: E731
    data, issues = result["data"], result["issues"]
    dropped = issues[issues["action"] == "Dropped"]
    print(f"Comments read:        {len(data) + len(dropped):,}")
    print(f"Dropped:              {len(dropped)}  ({', '.join(f'{r} x{c}' for r, c in dropped['reason'].str.replace(r" '.*", '', regex=True).value_counts().items())})")
    kept = issues[issues["action"] != "Dropped"]
    if len(kept):
        print(f"Ratings ignored:      {len(kept)}  (not 1-5)")
    print(f"Copies removed:       {int(data['is_duplicate'].sum())}  -> {len(result['unique']):,} unique comments")
    print(f"Typo fixes learned:   {len(result['typo_map'])}  e.g. "
          + ", ".join(f"{a}->{b}" for a, b in list(result["typo_map"].items())[:4]))
    print("\nChoosing the number of themes (stability: the same themes come back on 80% samples, 1 = always;"
          "\ncoherence: top words appear together in comments, 0 = no more than chance):")
    print(result["found"]["choice"].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nDiscovered themes ({result['found']['k']}):")
    themes = result["themes"][["theme", "comments", "share_of_comments", "avg_sentiment", "avg_rating"]].copy()
    themes["share_of_comments"] = themes["share_of_comments"].map(pct)
    print(themes.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nAnalyst themes (a comment can have several):")
    analyst = result["analyst"][["theme", "comments", "share_of_comments", "avg_sentiment", "avg_rating"]].copy()
    analyst["share_of_comments"] = analyst["share_of_comments"].map(pct)
    print(analyst.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nTrend: last {window} months vs the {window} before (significant only):")
    trend = result["trend"][result["trend"]["verdict"] != "No clear change"].copy()
    for column in ("share_prior", "share_recent"):
        trend[column] = trend[column].map(pct)
    print(trend[["theme", "share_prior", "share_recent", "change_points", "p_value", "verdict"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3g}") if len(trend) else "  none")
    print("\nRating drivers (share in 1-2 star minus share in 4-5 star, percentage points):")
    drivers = result["drivers"].copy()
    for column in ("share_in_low_ratings", "share_in_high_ratings"):
        drivers[column] = drivers[column].map(pct)
    print(drivers.head(6).to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    v = result["validation"]
    if v.get("rated"):
        print(f"\nSentiment vs star ratings ({v['rated']:,} rated unique comments):")
        print(v["confusion"].to_string())
        print(f"Accuracy (3 classes): {pct(v['accuracy'])}   "
              f"Clear cases (1-2 vs 4-5 stars, words not neutral): {pct(v['clear_accuracy'])} of {v['clear_cases']:,}")
        if v["by_noise"] is not None:
            print(v["by_noise"].to_string(index=False, float_format=lambda x: f"{x:.1%}"))
    truth = result["truth"]
    if truth:
        print(f"\nCheck against the true themes: adjusted Rand index {truth['ari']:.3f}, purity {truth['purity']:.1%}")
        for line in truth["merged"] + truth["split"]:
            print("  - " + line)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Find, count and trend themes in free-text customer feedback.")
    parser.add_argument("--input", type=Path, default=HERE / "data" / "feedback.csv", help="CSV or Excel file")
    parser.add_argument("--config", type=Path, default=HERE / "config" / "settings.yaml")
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    parser.add_argument("--charts-dir", type=Path, default=HERE / "images")
    parser.add_argument("--text-column", help="column holding the comment")
    parser.add_argument("--date-column", help="column holding the date")
    parser.add_argument("--rating-column", help="column holding the 1-5 rating ('' if none)")
    parser.add_argument("--id-column", help="column holding a comment id")
    parser.add_argument("--segments", help="comma-separated segment columns, e.g. channel,region")
    parser.add_argument("--topics", type=int, help="fix the number of themes instead of choosing it")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args)
    result = analyse(args.input, cfg)
    window = cfg["trend"]["window_months"]
    print_report(result, window)

    workbook = args.output_dir / "feedback_analysis.xlsx"
    write_workbook(build_sheets(result), workbook)
    args.charts_dir.mkdir(parents=True, exist_ok=True)
    chart_volume(result["themes"], args.charts_dir / "theme_volume.png")
    result["growth_theme"] = fastest_growing_complaint(result)
    chart_trend(result["monthly"], result["trend"], result["growth_theme"], window, args.charts_dir / "trend.png")
    if result["validation"].get("rated"):
        chart_drivers(result["drivers"][~result["drivers"]["theme"].str.startswith("[A]")],
                      args.charts_dir / "rating_drivers.png")
    print(f"\nSaved: {workbook} and charts in {args.charts_dir}  ({time.perf_counter() - _START:.1f} sec in total, "
          f"{result['seconds']:.1f} sec of analysis)")
    return result


_START = time.perf_counter()

if __name__ == "__main__":
    sys.exit(0 if main() else 1)
