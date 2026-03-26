import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,accuracy_score,classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import nltk
from nltk.corpus import stopwords 
nltk.download('punkt')
nltk.download('stopwords')


fake=pd.read_csv(r"C:\Users\Aaditya Saini\Desktop\Fakenews\data\Fake.csv")
true=pd.read_csv(r"C:\Users\Aaditya Saini\Desktop\Fakenews\data\True.csv")
fake['label']=0
true['label']=1
data=pd.concat([fake,true],axis=0)

import nltk
from nltk.corpus import stopwords

nltk.download('punkt_tab')      # keep this if you saw LookupError for punkt_tab
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def preprocess_text(value):
    value = str(value).lower()
    tokens = nltk.word_tokenize(value)
    return [word for word in tokens if word.isalpha() and word not in stop_words]

for col in ['text', 'title']:
    data[col] = data[col].fillna('').apply(preprocess_text)


tfidf_vectorizer = TfidfVectorizer(max_features=5000)
text_tfidf = tfidf_vectorizer.fit_transform(data['text'].apply(lambda x: ' '.join(x)))
title_tfidf = tfidf_vectorizer.transform(data['title'].apply(lambda x: ' '.join(x)))

X=text_tfidf
y=data['label']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

naive_bayes_model=MultinomialNB()
naive_bayes_model.fit(X_train,y_train)
y_prediction=naive_bayes_model.predict(X_test)
accuracy=accuracy_score(y_test,y_prediction)
confusion=confusion_matrix(y_test,y_prediction)
classification_rep=classification_report(y_test,y_prediction)

from sklearn.tree import DecisionTreeClassifier
decision= DecisionTreeClassifier()
decision.fit(X_train,y_train)

def evaluate(model,X_test,y_test):
    y_pred=model.predict(X_test)
    accuracy=accuracy_score(y_test,y_pred)
    confusion=confusion_matrix(y_test,y_pred)
    classification_rep=classification_report(y_test,y_pred)
    return accuracy,confusion,classification_rep

from sklearn.linear_model import PassiveAggressiveClassifier
passive=PassiveAggressiveClassifier()
passive.fit(X_train,y_train)
def eval_passive(model,X_test,y_test):
    y_pred=model.predict(X_test)
    accuracy=accuracy_score(y_test,y_pred)
    confusion=confusion_matrix(y_test,y_pred)
    classification_rep=classification_report(y_test,y_pred)
    return accuracy,confusion,classification_rep

from sklearn.ensemble import RandomForestClassifier
random_forest=RandomForestClassifier()
random_forest.fit(X_train,y_train)
def eval_random_forest(model,X_test,y_test):
    y_pred=model.predict(X_test)
    accuracy=accuracy_score(y_test,y_pred)
    confusion=confusion_matrix(y_test,y_pred)
    classification_rep=classification_report(y_test,y_pred)
    return accuracy,confusion,classification_rep
rf_accuracy,rf_confusion,rf_classification=eval_random_forest(random_forest,X_test,y_test)

from sklearn.linear_model import LogisticRegression
logistic=LogisticRegression()
logistic.fit(X_train,y_train)
def eval_logistic(model,X_test,y_test):
    y_pred=model.predict(X_test)
    accuracy=accuracy_score(y_test,y_pred)
    confusion=confusion_matrix(y_test,y_pred)
    classification_rep=classification_report(y_test,y_pred)
    return accuracy,confusion,classification_rep
logistic_accuracy,logistic_confusion,logistic_classification=eval_logistic(logistic,X_test,y_test)

from sklearn.metrics import precision_score, recall_score, f1_score
lr_test_predictions = logistic.predict(X_test)
lr_test_precision = precision_score(y_test, lr_test_predictions)
lr_test_recall = recall_score(y_test, lr_test_predictions)
lr_test_f1 = f1_score(y_test, lr_test_predictions)


import nltk
from nltk.corpus import stopwords

# Define a function for predicting titles
def predict_title(title_text):
    # Preprocess the title
    preprocessed_title_text = title_text.lower()
    preprocessed_title_text = nltk.word_tokenize(preprocessed_title_text)
    preprocessed_title_text = [word for word in preprocessed_title_text if word not in stop_words]

    # Convert the preprocessed text into TF-IDF vectors
    tfidf_vector = tfidf_vectorizer.transform([" ".join(preprocessed_title_text)])

    # Make the prediction
    prediction = naive_bayes_model.predict(tfidf_vector)

    return prediction

# Get user input for two titles
title_text_1 = input("Enter the first title: ")  # Example: "donald trump sends out embarrassing new year" 
title_text_2 = input("Enter the second title: ")
# Predict and display results for both titles
prediction_1 = predict_title(title_text_1)
prediction_2 = predict_title(title_text_2)

if prediction_1 == 1:
    print("Title 1: The news is likely true.")
else:
    print("Title 1: The news is likely fake.")

if prediction_2 == 1:
    print("Title 2: The news is likely true.")
else:
    print("Title 2: The news is likely fake.")


