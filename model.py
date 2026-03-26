import pandas as pd
import nltk
from nltk.corpus import stopwords
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


def ensure_nltk_resource(resource_path, download_name):
    try:
        nltk.data.find(resource_path)
    except LookupError:
        nltk.download(download_name, quiet=True)


ensure_nltk_resource("tokenizers/punkt", "punkt")
ensure_nltk_resource("tokenizers/punkt_tab", "punkt_tab")
ensure_nltk_resource("corpora/stopwords", "stopwords")

stop_words = set(stopwords.words("english"))


def preprocess_text(value):
    value = str(value).lower()
    tokens = nltk.word_tokenize(value)
    return [word for word in tokens if word.isalpha() and word not in stop_words]


fake = pd.read_csv(r"C:\Users\Aaditya Saini\Desktop\Fakenews\data\Fake.csv")
true = pd.read_csv(r"C:\Users\Aaditya Saini\Desktop\Fakenews\data\True.csv")
fake["label"] = 0
true["label"] = 1
data = pd.concat([fake, true], axis=0)

for col in ["text", "title"]:
    data[col] = data[col].fillna("").apply(preprocess_text)

tfidf_vectorizer = TfidfVectorizer(max_features=5000)
text_tfidf = tfidf_vectorizer.fit_transform(data["text"].apply(lambda x: " ".join(x)))

X = text_tfidf
y = data["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

random_forest = RandomForestClassifier(random_state=42)
random_forest.fit(X_train, y_train)


def predict_title(title_text):
    preprocessed_title_text = preprocess_text(title_text)
    tfidf_vector = tfidf_vectorizer.transform([" ".join(preprocessed_title_text)])
    prediction = random_forest.predict(tfidf_vector)
    return int(prediction[0])


title_text_1 = input("Enter the first title: ").strip()
title_text_2 = input("Enter the second title: ").strip()

prediction_1 = predict_title(title_text_1)
prediction_2 = predict_title(title_text_2)

print("Title 1:", "The news is likely true." if prediction_1 == 1 else "The news is likely fake.")
print("Title 2:", "The news is likely true." if prediction_2 == 1 else "The news is likely fake.")


