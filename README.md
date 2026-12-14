# Customer Feedback Text Analytics (Python)

Turns thousands of free-text customer comments into **counted, trended themes with real example quotes**: what customers complain about, how many, whether it is getting worse, and which complaints drive 1-star ratings. It uses classic, explainable text methods (word counts, topic modelling, a sentiment word list), with no language model and no internet.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-TF--IDF%20%2B%20NMF-1F4E78?style=flat)
![Tests](https://img.shields.io/badge/tests-9%20passing-brightgreen)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## The Problem

An online electronics store receives about 500 comments a month from post-purchase surveys, support tickets and app-store reviews. Once a quarter someone reads a sample and reports "customers mention delivery a lot".

Nobody can answer the follow-up questions: **How many? Is it getting worse? What exactly is the complaint? Which problems actually cost us stars?** The comments are also messy: typos ("delivry", "recieved"), Indian-English and Hinglish filler ("yaar", "pls do the needful"), email signatures, and copy-pasted complaints that make one angry customer look like eighty.

## The Solution

```bash
python feedback_analytics.py
```

```mermaid
flowchart LR
    A[Comments file<br/>CSV or Excel] --> B[Check input<br/>blank, bad dates, bad ratings]
    B --> C[Clean<br/>signatures, typos, synonyms, filler]
    C --> D[Remove copies<br/>templated and pasted comments]
    D --> E[Discover themes<br/>TF-IDF + NMF]
    D --> F[Analyst themes<br/>keyword list]
    D --> G[Sentiment<br/>word list]
    E & F & G --> H[Insight tables<br/>volume, trend, rating drivers, segments]
    H --> I[Excel workbook + charts]
```

1. **Check the input.** Blank comments and unreadable dates are dropped and listed with a reason; impossible ratings are ignored, not guessed.
2. **Clean.** Lower-case; strip signatures and greetings; fix common misspellings from a list, and learn other typos from the data (a rare word very close to a common word, such as "deliverd" and "delivered"); map synonyms ("customer care" and "customer service" both become "customer support"); mask order numbers. All rules are in `config/text_rules.yaml`.
3. **Remove copies.** Two comments of 8 or more words that are at least 90% similar, within 31 days of each other, count once. Short comments such as "good product" are naturally repeated by different people, so they are never merged.
4. **Discover themes.** TF-IDF turns each comment into word weights: a word scores high when it is frequent in that comment but rare overall. Single words and pairs of neighbouring words are both used. NMF (non-negative matrix factorisation) then finds groups of words that tend to appear together. Each group is a theme. It gets an automatic label from its top words, a count, and the 3 comments that belong to it most strongly.
5. **Apply analyst themes** from `config/analyst_themes.yaml` (for example "Refund and returns": refund, return pickup...). Discovered themes can change from month to month; these stay fixed, so reports stay comparable.
6. **Score sentiment** with a word list (`config/sentiment_lexicon.yaml`) and check it against star ratings.
7. **Build insight tables and charts.**

## Results on the Sample Data

```
Comments read:        6,021
Dropped:              10  (Blank comment x6, Unreadable date x4)
Ratings ignored:      5  (not 1-5)
Copies removed:       456  -> 5,555 unique comments
Typo fixes learned:   261  e.g. reected->rejected, saisfied->satisfied, defectie->defective, withot->without
```

### 1. How many themes? A choice made by checking, not by guessing

The model is fitted for 6 to 12 themes. Two plain-language measures are reported for each:

- **Stability**: refit the model on three random 80% samples of the comments. Do the same themes come back (overlap of their top 10 words)? 1.0 means identical themes every time. Too few themes force unrelated complaints together; too many split them arbitrarily. Either way the themes change from sample to sample.
- **Coherence (NPMI)**: do a theme's top words really appear together in the same comments? 0 means no more often than chance.

```
 k  stability  coherence  reconstruction_error    chosen
 6      0.695      0.003                69.835
 7      0.696      0.002                69.199
 8      0.735     -0.018                68.567
 9      0.783     -0.035                68.029 <- chosen
10      0.680     -0.041                67.410
11      0.718     -0.051                66.841
12      0.677     -0.057                66.294
```

**What this says:** 9 themes are the most stable. Coherence only falls as themes get narrower, so on its own it would always pick the smallest number tried. It is reported, but it is not used to choose.

### 2. What customers talk about

![Theme volume](images/theme_volume.png)

| Discovered theme | Comments | Share | Avg sentiment | Avg rating |
|---|---|---|---|---|
| quality / use / bad | 1,984 | 35.7% | -0.24 | 2.55 |
| delivery / date / postponed | 975 | 17.6% | -0.48 | 2.10 |
| payment / failed / app | 659 | 11.9% | -0.37 | 2.07 |
| support / customer / support resolved | 650 | 11.7% | -0.24 | 2.29 |
| return / pickup / refund | 522 | 9.4% | -0.23 | 2.40 |
| rs / refund / waiting | 276 | 5.0% | -0.23 | 2.13 |
| battery life / superb / awesome | 181 | 3.3% | +0.41 | 3.58 |
| works / described / loved | 179 | 3.2% | +0.61 | 3.98 |
| great / buy / sale | 129 | 2.3% | +0.59 | 3.81 |

Each theme comes with real quotes, for example the top three for **payment / failed / app**:

> Yaar payment failed but money was debited from my account. Please fix the app update. *(2 stars)*
> Payment failed but money was debited from our account. Please fix the app update. *(2 stars)*
> Payment failed but amount was debited from my account. Please fix the app update. Very disappointed. *(2 stars)*

The analyst themes, applied alongside (a comment can have several):

| Analyst theme | Comments | Share | Avg sentiment | Avg rating |
|---|---|---|---|---|
| Delivery delay | 759 | 13.7% | -0.53 | 2.03 |
| Refund and returns | 742 | 13.4% | -0.26 | 2.28 |
| Customer support | 603 | 10.9% | -0.26 | 2.27 |
| Damaged on arrival | 499 | 9.0% | -0.71 | 2.00 |
| Payment failure | 422 | 7.6% | -0.44 | 2.00 |
| Installation | 414 | 7.5% | -0.32 | 2.24 |
| Pricing and offers | 391 | 7.0% | -0.29 | 2.58 |
| App problems | 308 | 5.5% | -0.45 | 1.92 |

**What this says:** delivery, payment, support and refunds come out cleanly as their own themes. The largest theme, "quality / use / bad", is a catch-all: product defects, damaged parcels, installation and pricing complaints ended up together (see the honest check below). This is the reason the analyst themes exist. "Damaged on arrival" (9.0%) and "Installation" (7.5%) are invisible in the discovered themes but clear in the fixed list.

### 3. What is getting worse

![Trend](images/trend.png)

The last 3 months are compared with the 3 months before, using a two-proportion test (could a change this size happen by chance?). A theme is reported as growing or shrinking only if p < 0.01 **and** the change is at least 2 percentage points. The bar is strict because 17 themes are tested at once.

```
Trend: last 3 months vs the 3 before (significant only):
                 theme share_prior share_recent  change_points  p_value verdict
payment / failed / app       10.1%        16.8%           6.68 1.27e-07 Growing
   [A] Payment failure        5.4%        11.8%           6.45 5.43e-10 Growing
      [A] App problems        4.7%         8.7%           4.03 1.37e-05 Growing
```

*`[A]` = analyst theme.*

**What this says:** payment failures and app problems after an update have risen sharply since September. All three views (one discovered, two analyst) agree. The other 14 themes show no clear change. Two smaller findings:
- **The 3-month window matters.** Comparing November with October alone gives +1.0 points for "payment / failed / app" with p = 0.67, which is indistinguishable from noise. One month is too small a sample to see a steady rise.
- **Removing copies matters.** In June about 80 near-identical "refund not received, I will approach the consumer forum" comments arrived from one templated campaign. Without de-duplication the June share of "Refund and returns" reads **26.0%**; with it, **14.4%**, in line with other months.

### 4. What drives 1-star ratings

![Rating drivers](images/rating_drivers.png)

For each theme: its share among 1-2 star comments minus its share among 4-5 star comments.

```
                      theme share_in_low_ratings share_in_high_ratings  difference_points  p_value
delivery / date / postponed                21.3%                 10.1%               11.2 1.28e-14
         [A] Delivery delay                17.2%                  7.5%                9.7 2.91e-13
     payment / failed / app                13.9%                  5.9%               8.05 3.04e-11
     [A] Damaged on arrival                10.7%                  4.3%                6.4 2.94e-09
        [A] Payment failure                 9.8%                  3.8%               5.94 8.11e-09
           [A] App problems                 7.1%                  2.2%               4.86 2.77e-08
```

**What this says:** late delivery is the biggest single reason for low ratings, followed by the growing payment problem and damaged parcels. Refunds are frequent but hurt ratings less than their volume suggests ("return / pickup / refund" is only +0.5 points). The catch-all theme shows -5.8 only because it also absorbed some praise.

### 5. Where it happens (segments)

The **Segments** sheet gives every theme's share inside each channel, region and product, with an index against the overall share (100 = average). Two examples from the run:

| Segment | Theme | Share in segment | Index |
|---|---|---|---|
| App review | payment / failed / app | 18.1% | 153 |
| Survey | payment / failed / app | 7.7% | 65 |
| TV & Audio | Installation (analyst) | 17.8% | 239 |
| Accessories | Installation (analyst) | 0.9% | 12 |

**What this says:** the payment problem shows up mainly in app-store reviews, so a survey-only report would understate it. Installation complaints belong to TVs and appliances, as expected.

### 6. Sentiment: how far a word list can be trusted

The score adds up word values from a small list (good +2, broken -3, "value for money" +3, "not received" -2...). It then applies four rules: a negation flips the next words ("not good" is negative, but less so than "bad"); "very" and "extremely" strengthen them; after "but" the second half counts more ("good phone but battery is terrible" is negative); and the total is squashed to -1..+1. It is checked against the star ratings (1-2 = negative, 3 = neutral, 4-5 = positive):

```
Sentiment vs star ratings (3,901 rated unique comments):
sentiment_label  Negative  Neutral  Positive
rating_label
Negative             1685      485       130
Neutral               394      138        79
Positive              320      107       563
Accuracy (3 classes): 61.2%   Clear cases (1-2 vs 4-5 stars, words not neutral): 83.3% of 2,698
   kind  count  accuracy
  mixed    450     55.1%
  plain   3366     63.4%
sarcasm     85      5.9%
```

**What this says, honestly:**
- When the stars are clearly good or bad and the comment contains opinion words, the word list agrees **83%** of the time. Across all three classes it agrees only **61%** of the time.
- **3-star comments are mostly missed.** Few people write "average"; their words are usually just as negative or positive as anyone else's.
- **Many complaints have no opinion words at all.** "Return request rejected without any reason" states a fact, so 485 low-rated comments score neutral.
- **Sarcasm defeats it completely (5.9% correct).** "Amazing custmer care, nobody answers the phone. Loved it." scores +0.84 on a 1-star comment.
- **Mixed comments are a coin toss (55%)**, and the star rating itself is noisy: some customers give 5 stars to a complaint.

Use the score to rank and compare themes, not to judge single comments. The **Sentiment Misses** sheet lists the worst disagreements for review.

### 7. Honest check against the true themes

The sample data records the true theme of every comment (the analysis never sees it). Agreement between the 9 discovered themes and the 9 true themes:

```
Check against the true themes: adjusted Rand index 0.321, purity 60.1%
  - 'quality / use / bad' mixes product_quality (33%), praise (21%), damaged_item (20%)
  - pricing_offers is split across 'quality / use / bad' (43%), 'payment / failed / app' (21%)
  - refund_return is split across 'return / pickup / refund' (52%), 'rs / refund / waiting' (39%)
```

- **Adjusted Rand index** (0 = no better than random grouping, 1 = perfect): **0.32**, a modest match.
- **Purity** (share of comments whose discovered theme's main true theme is their own): **60%**.
- **Found cleanly:** delivery delay, payment / app, customer support, refunds.
- **Merged:** product quality, damaged parcels, installation and pricing ended up in one catch-all theme. Their comments share generic words ("box", "quality", "received").
- **Split:** refunds became two themes, "return pickup" and "amount deducted / waiting". Arguably that is a useful distinction rather than an error.

On its own, unsupervised theme discovery is a good first pass but not a reporting standard. The practical setup is the one built here: discovered themes to spot what is new, plus a fixed analyst list for the monthly numbers.

## Output

`output/feedback_analysis.xlsx`:

| Sheet | Contents |
|---|---|
| Summary | Counts from the run, sentiment accuracy, truth check (when available) |
| Themes | Every discovered and analyst theme: top terms or keywords, count, share, sentiment, average rating |
| Examples | 3 representative real comments per theme |
| Trend | Recent vs prior window and last month vs previous month, with p-values and a verdict |
| Monthly Share | Share of each month's comments for every theme |
| Rating Drivers | Share in 1-2 star vs 4-5 star comments, difference and p-value |
| Segments | Theme share and index by channel, region and product |
| Theme Choice | Stability, coherence and fit for each number of themes tried |
| Sentiment Validation | Confusion table and accuracy against star ratings |
| Sentiment Misses | Comments where the word list and the stars disagree most |
| Truth Check | Discovered vs true theme cross-table (sample data only) |
| Comment Tags | Every comment with its cleaned text, theme, analyst themes, sentiment and duplicate flag |
| Input Issues | Every dropped or corrected row with the reason |

## What It Handles

| Situation | How |
|---|---|
| Typos | A spelling list, plus typos learned from the data (261 in the sample) |
| Hinglish / Indian-English filler | "yaar", "bhai", "pls do the needful" removed before theme discovery (configurable list) |
| Signatures and greetings | "Sent from my iPhone", "Thanks & Regards, Ravi", "Dear sir/madam" stripped by pattern |
| Synonyms | "customer care", "customer service", "cust care" all count as "customer support" |
| Copy-paste and templated campaigns | Near-duplicate detection; order numbers masked so a template is still recognised |
| Negation and "but" | "not good" is negative; the part after "but" carries more weight |
| Noise posing as a trend | A two-proportion test with a strict p-value and a minimum change |
| Stable monthly categories | Analyst-defined keyword themes applied alongside the discovered ones |
| Bad input rows | Blank comments, unreadable dates and impossible ratings are listed with a reason, never silently dropped |
| Your own file | Column names from `config/settings.yaml` or command-line options; CSV or Excel |

## How to Use

```bash
pip install -r requirements.txt
```

Recreate the sample data (optional, it is already in `data/`):

```bash
python make_sample_data.py
```

Run on the sample data:

```bash
python feedback_analytics.py
```

Run on your own file:

```bash
python feedback_analytics.py --input "C:/Data/feedback_nov.xlsx" --text-column "Feedback" --date-column "Created On" --rating-column "Stars" --segments "Channel,Region"
```

Fix the number of themes, for example to keep it constant from month to month:

```bash
python feedback_analytics.py --topics 9
```

Run the tests:

```bash
python -m pytest
```

| Option | Default | Meaning |
|---|---|---|
| `--input` | `data/feedback.csv` | CSV or Excel file of comments |
| `--config` | `config/settings.yaml` | Settings file (columns, thresholds, rule files) |
| `--output-dir` | `output` | Where the workbook is written |
| `--charts-dir` | `images` | Where the PNG charts are written |
| `--text-column` / `--date-column` | `comment` / `date` | Required columns |
| `--rating-column` | `rating` | 1-5 stars; pass `""` if there is none |
| `--id-column` | `comment_id` | Optional id; row numbers are used if missing |
| `--segments` | `channel,region,product` | Comma-separated breakdown columns |
| `--topics` | chosen from 6-12 | Fix the number of discovered themes |

Everything else (similarity threshold for copies, trend window and p-value, word lists, analyst themes) lives in the YAML files under `config/`, with a comment on every line.

## About the Data and the Method's Limits

The 6,021 comments are **generated** (`make_sample_data.py`, fixed seed) from phrase templates around 9 themes with known shares. Wording is varied, and typos, filler, signatures, mixed-topic comments, sarcasm, 239 pasted copies and an 80-comment templated campaign are planted on purpose. App and payment complaints were set to grow from 6% to 13-22% of comments in September to November.

Limits to keep in mind:
- Template-made text is more repetitive than real feedback. The copy check found 307 of the 319 planted copies, plus 149 comments that are near word-for-word repeats by construction. On real data the same settings should flag fewer.
- Theme labels are built from top words, so they read like "rs / refund / waiting". An analyst should rename them before a report goes out.
- Discovered themes depend on the data: another month may give different themes. Use the analyst list for month-on-month numbers.
- The sentiment word list knows only the words it is given. It misses sarcasm, mixed opinions and factual complaints (see section 6).
- Each comment gets one discovered theme (the strongest), even when it mentions two topics. The analyst themes allow several.

## Project Structure

```
customer-feedback-text-analytics/
├── feedback_analytics.py      # cleaning, de-duplication, themes, sentiment, insight tables, charts, workbook
├── make_sample_data.py        # recreates the sample comments (fixed seed)
├── config/
│   ├── settings.yaml          # columns, thresholds, file locations
│   ├── text_rules.yaml        # signatures, spelling, synonyms, stop and filler words
│   ├── sentiment_lexicon.yaml # sentiment words, phrases, negators, intensifiers
│   └── analyst_themes.yaml    # fixed keyword themes
├── data/
│   └── feedback.csv           # 6,021 sample comments
├── tests/
│   └── test_feedback.py
├── images/                    # charts shown in this README
├── requirements.txt
├── README.md
└── LICENSE
```

## Roadmap

- [ ] Let an analyst rename discovered themes once and keep the names in later runs by matching top words
- [ ] Assign a second theme when a comment is clearly about two things
- [ ] Track which new words appear this month that never appeared before (early warning for new issues)

---

**Author:** [Swaminathan Narayanan](https://www.linkedin.com/in/swaminathan-narayanan-9781a7154/): Data Analytics | Excel & VBA Automation | Python | SQL | Power BI
