# SMS Spam Detection

A machine learning project that classifies text messages as **ham** (normal) or **spam** using Python and Natural Language Processing.

## What Problem It Solves
Automatically filters out unwanted/scam SMS messages by learning word patterns from real labeled text data.

## Tools Used
- Python
- Pandas & Matplotlib
- scikit-learn (`CountVectorizer`, `MultinomialNB`)

## Dataset
- **Source:** UCI SMS Spam Collection
- **Total messages:** 5,572 (4,825 ham, 747 spam)

## Results
- **Model Accuracy:** 99.19% on the 20% test split
- Successfully classifies unseen test messages as spam or ham.

![Ham vs Spam Distribution](spam_distribution.png)

## How to Run
1. Install dependencies: `pip install pandas matplotlib scikit-learn`
2. Run: `python spam_detector.py`
