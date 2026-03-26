# Fake News Detection

This project classifies news content as fake or true using TF-IDF features, NLTK text preprocessing, and classical machine learning models.

It includes:
- A notebook for end-to-end exploration and model comparison
- A Python script for direct command-line predictions

## Project Structure

    Fakenews/
    |-- fake_news.ipynb
    |-- model.py
    |-- README.md
    |-- data/
    |   |-- Fake.csv
    |   -- True.csv
    -- docs/
        -- images/
            |-- model-comparison-chart.png
            -- naive-bayes-confusion-matrix.png

## Dataset

Data files:
- data/Fake.csv
- data/True.csv

Common columns include title, text, subject, and date. The pipeline adds a binary label:
- 0 = fake news
- 1 = true news

## Pipeline Summary

The workflow used in this project:
1. Load and merge fake/true datasets
2. Clean and tokenize text using NLTK
3. Remove stopwords and keep alphabetic tokens
4. Build TF-IDF features with up to 5000 terms
5. Train supervised classifiers
6. Evaluate and predict on new titles

## Models

Models explored in the notebook include:
- Multinomial Naive Bayes
- Logistic Regression
- Random Forest
- Passive Aggressive Classifier
- Decision Tree

The standalone script currently trains a Random Forest model.

## Visual Results

Naive Bayes confusion matrix:

![Naive Bayes confusion matrix](docs/images/naive-bayes-confusion-matrix.png)

Model comparison chart:

![Model comparison chart](docs/images/model-comparison-chart.png)

## Setup

1. Create and activate a virtual environment
2. Install dependencies:

    pip install numpy pandas scikit-learn nltk matplotlib seaborn notebook

## Run The Notebook

Start Jupyter Notebook:

    jupyter notebook fake_news.ipynb

Run all cells from top to bottom.

## Run The Script

Run the command:

    python model.py

The script trains the model and asks for two news titles, then prints predictions for both.

## Important Note

The current model.py uses absolute Windows paths for dataset files. If you move the project folder, update those paths or switch to relative paths such as data/Fake.csv and data/True.csv.

## Future Improvements

- Save and reuse a trained model instead of retraining every run
- Add a requirements.txt file for reproducible setup
- Add unit tests for preprocessing and prediction functions
- Add CLI arguments for single-title prediction and batch input
