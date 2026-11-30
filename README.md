# TicketSort

A small text classifier that sorts support tickets into five categories (billing, technical issue, account access, feature request, general question) and shows the words behind each prediction.

Live demo: https://ticketsort.onrender.com (free hosting: the first load after idle can take up to a minute)

![TicketSort on mobile](docs/mobile-result.png) ![Metrics on mobile](docs/mobile-metrics.png)

## What it does
- TF-IDF (unigrams and bigrams) plus logistic regression, built with scikit-learn.
- Training runs at build time (`python -m app.train`). It compares Naive Bayes, a linear SVM and logistic regression with 5-fold cross-validation on the training split, then scores the served model on a held-out test split.
- The API returns class probabilities, the words that contributed most to the predicted class (coefficient x TF-IDF value), and a low-confidence flag when the input has almost no known words.
- A FastAPI backend serves a mobile-first page with the prediction, the model comparison, per-category scores and a confusion matrix.

## Honest limits
- **The data is synthetic.** Tickets are generated from phrase pools with some typos and mixed-topic sentences. All names and text are fictional. Scores on this data say little about real customer tickets, and a real project would need real labelled text.
- Exact repeated texts are removed before the train/test split, but the test tickets still come from the same phrase pools as the training tickets.
- Logistic regression is served for its probabilities and per-word weights, even though the linear SVM scored slightly higher in cross-validation.
- Do not paste private data into the demo.

## Run locally
```
pip install -r requirements.txt
python -m app.train
uvicorn app.main:app --reload
pytest
```

## Deploy (Render free)
Build: `pip install -r requirements.txt && python -m app.train`  Start: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

A project by Sandeep Sagar
