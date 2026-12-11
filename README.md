# Customer Feedback Analysis for Rented Designer Fashion

Two machine learning models built on ~190,000 Rent the Runway customer reviews:

1. **Sentiment model**: reads a review (title + text) and predicts *negative / neutral / positive*.
2. **Fit model**: predicts, *before* a rental, whether an item will *fit / run small / run large*.

Plus an analysis of where customers are unhappy and what a retailer could do about it.

---

## 1. Problem statement

A rental platform receives thousands of reviews and cannot read them all. This project asks:

- Can we **automatically flag unhappy customers** from review text?
- **What drives dissatisfaction**, and is sizing a bigger problem than style or quality?
- Can we **warn about fit problems before the rental happens**?

**Who could use it:** customer care (triage of negative reviews), merchandising (which categories disappoint), product teams (sizing guidance per item).

## 2. Data

- **Source:** Rent the Runway reviews dataset (`renttherunway_final_data.json`, one JSON record per line). *https://tullie.ai/blog/renttherunway-dataset-deep-dive-into-fashion-fit-context-and-recommendation-challenges* The raw file is not included in this repo.
- **Size:** 192,544 raw reviews, 190,088 after cleaning. Reviews dated 2010-2018 (mostly 2014-2017).
- **Key columns:** review text, review title, rating (2-10), fit (fit / small / large), item id, category, occasion, customer measurements (height, weight, bust size, body type, age), rented size.

**Cleaning:** removed rows with missing rating or text (82), reviews under 3 words, and duplicate review texts (done *before* splitting, to avoid train/test leakage).

**Split:** 80/20 stratified train/test (152,070 / 38,018). The test set was locked until the final evaluation; model choices used a validation split carved from the training data.

## 3. Part 1: Sentiment model

**Labels** come from ratings: 8-10 = positive, 6 = neutral, 2-4 = negative.

| Class | Share of reviews |
|---|---|
| Positive | 92.4% |
| Neutral | 5.6% |
| Negative | 2.0% |

The data is **heavily imbalanced**: a model that always says "positive" is 92% accurate and useless. So models are compared on **macro F1** (every class counts equally), not accuracy.

**Model progression (validation set unless noted):**

| Step | Accuracy | Macro F1 |
|---|---|---|
| Always predict "positive" | 0.924 | 0.32 |
| TF-IDF + Logistic Regression | 0.931 | 0.50 |
| + class balancing | 0.869 | 0.55 |
| + review title as extra text | 0.886 | 0.59 |
| **Final model, held-out test set** | **0.880** | **0.576** |

Final model: TF-IDF (1-2 word n-grams) on title + text, Logistic Regression with balanced class weights. On the test set it finds about half of the negative reviews (recall ~0.50), and about a third of the reviews it flags are truly negative (precision ~0.33). That makes it suitable for **triage** (routing reviews to a human), not for automatic decisions.

**Error analysis highlights**

- I hypothesised that many negative reviews were about delivery or condition rather than the dress. **The data said otherwise**: about 4% of negative reviews mention such problems, and so do about 4% of positive ones.
- The larger issue is **label noise**: ratings and text sometimes disagree (e.g. a 2-rated review reading "Wonderful dress, felt great!", or an 8-rated review saying the item was too small to wear). Because labels come from ratings, these appear as model "errors". This limits how high any model can score.
- Adding the review **title** helped more than changing the algorithm.

## 4. Part 2: Fit model

**Goal:** predict fit / small / large using only information available *before* the rental.

**Target leakage avoided:** the review text is not used for this model, because a review saying "ran small" would give away the answer, and no review exists at prediction time.

**Features:** height, weight, BMI, bust band and cup, age, rented size, body type, category, and **item statistics** (share of past reviews of that item saying small / large, review count, and rented size relative to the item's typical size). Item statistics are computed **out-of-fold** on training data so a row never sees its own label.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Always predict "fit" | 0.737 | 0.28 |
| Logistic Regression, body measurements + category | 0.346 | 0.33 |
| Logistic Regression + item id | 0.513 | 0.47 |
| Gradient boosting + item statistics (validation) | 0.539 | 0.49 |
| **Final model, held-out test set** | **0.537** | **0.491** |

**Findings**

- **Which item it is matters far more than the customer's measurements.** Body measurements alone barely beat the baseline; adding item information raised macro F1 from about 0.33 to about 0.47.
- On the test set the model catches about 67% of items that run small or large (recall), but only about 31-32% of its warnings are correct (precision). It is useful for **flagging items for a sizing note**, not for definite advice.
- The smoothing parameter for item statistics was tested at values from 1 to 200 and made no meaningful difference (macro F1 0.482-0.487).

## 5. Business insights

Share of reviews that are **not positive** (neutral or negative), from the full cleaned dataset:

| Finding | Numbers |
|---|---|
| Fit is the biggest driver of dissatisfaction | Items that fit: 4.5%. Runs small: 17.2%. Runs large: 15.5%. |
| Fit problems are common | About 26% of reviews report an item running small (13.5%) or large (12.9%) |
| Everyday and work wear disappoints more than special occasions | Everyday 12.4%, work 11.3%, vs wedding 5.5%, formal affair 5.9% |
| Categories differ | Tops 12.0%, rompers 10.3%, jumpsuits 9.5%, gowns 5.2% |
| Over time | Fell from about 10.4% (2013) to about 6.3% (2016), then about 7.5% (2017) |

**Possible actions (suggestions, not measured results):**

1. Show item-specific sizing advice ("runs small, consider sizing up") on items the fit model flags.
2. Review quality and sizing of the weakest categories (tops, rompers, jumpsuits).
3. Route reviews predicted negative to customer care for follow-up.

The dataset has no revenue, cost or returns data, so **no financial impact is claimed**. Measuring it would need that data plus an A/B test.

## 6. Limitations

- **Label noise:** sentiment labels come from ratings, which do not always match the text.
- **Neutral class is hard:** "liked it, but..." reviews sit between positive and negative.
- **Cold start:** 99.7% of test rentals were for items seen in training, so fit results apply to items with history. For a brand-new item, performance would be closer to the body-measurements-only model.
- **Random split, not time-based:** performance on future data is untested.
- **Self-reported fit:** the fit label is what the customer said, not a measured outcome.
- **Old data (2010-2018):** findings describe that period.
- **Modest scores:** macro F1 of 0.58 (sentiment) and 0.49 (fit) are honest results on noisy data, not production-grade accuracy.

## 7. How to run

```bash
pip install -r requirements.txt
```

Place `renttherunway_final_data.json` in the project folder, then run the notebooks in order:

| Notebook | Purpose |
|---|---|
| `explore_data.ipynb` | Explore the dataset |
| `prep_data.ipynb` | Clean, create labels, split into train/test |
| `baseline.ipynb` | Sentiment baselines |
| `error_analysis.ipynb` | Where and why the sentiment model fails |
| `improve_model.ipynb` | Add review title, compare models |
| `final_eval.ipynb` | Final sentiment test evaluation |
| `fit_features.ipynb` | Clean measurement features |
| `fit_baseline.ipynb` | Fit baselines |
| `fit_improve.ipynb` | Item statistics + gradient boosting |
| `finalfit_eval.ipynb` | Final fit test evaluation |

Notebooks must sit next to the `data/` folder (not inside it).

## 8. Tools

Python 3.14, pandas, scikit-learn, NumPy, matplotlib, joblib.

## 9. Possible next steps

- Interactive demo (Streamlit) for both models.
- Compare against a fine-tuned transformer (e.g. DistilBERT) for sentiment.
- Time-based split to test performance on newer data.
- Handle cold-start items using category and size information.
