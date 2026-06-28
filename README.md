# Sentiment Analysis Project

This repository contains a complete sentiment analysis solution under `SENTIMENT ANALYSIS/`.
It is designed for submission and includes data preparation, model training, evaluation, and inference.

## Project Summary
- Objective: classify movie review text into positive or negative sentiment.
- Approach: text cleaning, TF-IDF feature extraction, Logistic Regression baseline, evaluation metrics and confusion matrix.
- Dataset: optional CSV `text,label` format, with fallback to NLTK `movie_reviews` corpus if no CSV is provided.

## Repository Structure
- `SENTIMENT ANALYSIS/sentiment_analysis.py` - main training and inference script.
- `SENTIMENT ANALYSIS/sentiment_analysis.ipynb` - notebook walkthrough for training and prediction.
- `SENTIMENT ANALYSIS/requirements.txt` - required Python packages.
- `SENTIMENT ANALYSIS/data/sample_sentiment_data.csv` - example dataset format.
- `SENTIMENT ANALYSIS/models/` - model artifacts created after training.
- `SENTIMENT ANALYSIS/results/` - saved metrics and confusion matrix image.

## Setup
1. Open a terminal in the project root: `c:\Users\thish pc\OneDrive\Documents\EDA Project`
2. Install dependencies using the workspace virtual environment:
   ```powershell
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install -r "SENTIMENT ANALYSIS\requirements.txt"
   ```

## Run training and evaluation
```powershell
.\.venv\Scripts\python.exe "SENTIMENT ANALYSIS\sentiment_analysis.py" --train
```

## Run inference on custom text
```powershell
.\.venv\Scripts\python.exe "SENTIMENT ANALYSIS\sentiment_analysis.py" --predict "This movie was excellent and engaging."
```

## Notes
- If you have your own labeled CSV file, pass `--csv "path/to/file.csv"`.
- If there is no CSV file available, the script automatically uses the built-in NLTK movie reviews dataset.

> This submission is ready to run and can be uploaded directly to a GitHub repository when you need a final project link.
