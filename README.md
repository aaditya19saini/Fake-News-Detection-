# Fake News Detection

This project builds a fake news classifier from news article text using classical NLP and machine learning. The workflow lives in `fake_news.ipynb`, where the dataset is cleaned, converted into TF-IDF features, and evaluated across several classifiers.

## What The Notebook Does

The notebook follows a simple end-to-end pipeline:

1. Load `Fake.csv` and `True.csv`
2. Label the records and merge both datasets
3. Clean article text and titles with NLTK tokenization and stopword removal
4. Convert text into TF-IDF vectors with up to 5000 features
5. Train and compare multiple classifiers
6. Test the model on example headlines with a small prediction helper

## Project Structure

```text
Fakenews/
|-- fake_news.ipynb
|-- README.md
|-- data/
|   |-- Fake.csv
|   `-- True.csv
`-- docs/
    `-- images/
        |-- model-comparison-chart.png
        `-- naive-bayes-confusion-matrix.png
```

## Dataset

The notebook uses two CSV files from the `data/` folder:

| File | Meaning | Approx. rows |
| --- | --- | ---: |
| `data/Fake.csv` | Fake news articles | 23,481 |
| `data/True.csv` | True news articles | 21,417 |

Available columns include `title`, `text`, `subject`, and `date`. A binary `label` is then added in the notebook:

- `0` = fake news
- `1` = true news

## Models Compared

The notebook trains and evaluates these models:

- Multinomial Naive Bayes
- Logistic Regression
- Random Forest
- Passive Aggressive Classifier
- Decision Tree

## Visual Walkthrough

### 1. Naive Bayes confusion matrix

This plot comes directly from the notebook after fitting the baseline Multinomial Naive Bayes model. It helps show how the first model separates fake and true articles before moving on to the stronger classifiers.

![Naive Bayes confusion matrix](docs/images/naive-bayes-confusion-matrix.png)

From the notebook output, the Naive Bayes baseline reaches about `92.43%` accuracy on the test split.

### 2. Final model comparison chart

The notebook finishes with a bar chart that compares the test-set Accuracy, Precision, Recall, and F1 score across the main models.

![Model comparison chart](docs/images/model-comparison-chart.png)

This makes the project easier to understand at a glance:

- Logistic Regression performs strongly and consistently
- Random Forest, Passive Aggressive, and Decision Tree all score very highly
- The chart is the quickest way to compare the trade-offs between models in one place

## Reported Test Metrics

These are the metrics printed in the notebook outputs:

| Model | Accuracy | Precision | Recall | F1 Score |
| --- | ---: | ---: | ---: | ---: |
| Naive Bayes | 0.9243 | 0.93 / 0.92 by class | 0.94 / 0.91 by class | 0.93 / 0.92 by class |
| Logistic Regression | 0.9857 | 0.9829 | 0.9870 | 0.9850 |
| Random Forest | Not separately printed in the chart cell | 0.9967 | 0.9979 | 0.9973 |
| Passive Aggressive | Not separately printed in the chart cell | 0.9932 | 0.9927 | 0.9929 |
| Decision Tree | 0.9949 | 0.9939 | 0.9953 | 0.9946 |

## How To Run

1. Install the required packages:

```bash
pip install numpy pandas scikit-learn nltk matplotlib seaborn notebook
```

2. Open the notebook:

```bash
jupyter notebook fake_news.ipynb
```

3. Run the cells from top to bottom.

The notebook downloads the required NLTK resources when needed.

## Example Prediction

The notebook includes a `predict_title()` helper that predicts whether a new headline is likely fake or true after applying the same preprocessing and TF-IDF transformation used during training.

```python
title = "donald trump sends out embarrassing new year"
prediction = predict_title(title)

if prediction == 1:
    print("The news is likely true.")
else:
    print("The news is likely fake.")
```

## Why The Images Matter

Adding the notebook images to the README makes the project easier to review without opening Jupyter first. A reader can immediately see:

- what one model's classification behavior looks like
- how the final comparison is presented
- that the project already produces interpretable outputs, not just code
