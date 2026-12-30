import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# 1. Load the dataset (tab-separated, no column headers)
df = pd.read_csv(
    "sms+spam+collection/SMSSpamCollection",
    sep="\t",
    names=["label", "message"]
)

print("Total messages:", len(df))
print(df["label"].value_counts())

# 2. Save a simple bar chart of ham vs spam
df["label"].value_counts().plot(kind="bar", color=["steelblue", "salmon"])
plt.title("Ham vs Spam Message Count")
plt.xlabel("Message Type")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("spam_distribution.png")
plt.close()

# 3. Split into training data (80%) and testing data (20%)
X_train, X_test, y_train, y_test = train_test_split(
    df["message"], df["label"], test_size=0.2, random_state=42
)

# 4. Turn text messages into word-count numbers
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 5. Train the model and check accuracy
model = MultinomialNB()
model.fit(X_train_vec, y_train)
predictions = model.predict(X_test_vec)

print("Model Accuracy:", round(accuracy_score(y_test, predictions) * 100, 2), "%")

# 6. Test it with your own message
sample = ["URGENT! You won a free cash prize. Claim now!"]
sample_vec = vectorizer.transform(sample)
print("Sample prediction:", model.predict(sample_vec)[0])