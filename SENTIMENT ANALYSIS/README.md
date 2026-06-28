# Sentiment Analysis Submission

This folder contains a complete sentiment analysis project for classifying text reviews as positive or negative.

## What is included
- `sentiment_analysis.py`: script for training, evaluation, and text prediction.
- `sentiment_analysis.ipynb`: notebook that demonstrates the full workflow.
- `requirements.txt`: package list for setup.
- `data/sample_sentiment_data.csv`: example CSV format.
- `models/`: saved model artifacts after training.
- `results/`: metrics and confusion matrix output.

## How it works
1. The script loads a CSV dataset with `text,label` columns.
2. If no CSV is provided, it uses NLTK movie reviews as fallback training data.
3. Text is cleaned and converted with TF-IDF.
4. A Logistic Regression classifier is trained.
5. The model is evaluated using accuracy, F1 score, and a confusion matrix.

## Run commands
Train the model:
```powershell
..\.venv\Scripts\python.exe sentiment_analysis.py --train
```
Predict sentiment for a sample text:
```powershell
..\.venv\Scripts\python.exe sentiment_analysis.py --predict "This film was superb and unforgettable."
```

## Submission-ready deliverables
- Training script and optional notebook
- Saved model artifact and evaluation output
- Clear instructions for setup and inference
