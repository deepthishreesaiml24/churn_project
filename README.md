# Churn Radar — Customer Churn Prediction System

**RISE Internship — Project 1: Industry-Oriented Machine Learning System for Customer Churn Prediction**

A complete, ready-to-run machine learning web application that predicts which
customers are likely to churn, with a polished interactive dashboard.

## What's inside

- **Synthetic but realistic dataset** (3,000 customers) with demographic,
  account, and behavioral features (`data/generate_data.py`).
- **Model training pipeline** (`model/train_model.py`) that trains and
  compares Random Forest, Gradient Boosting, and Logistic Regression models,
  picks the best by ROC-AUC, and saves the trained model + evaluation
  metrics.
- **Flask web app** (`app.py`) serving a REST API for predictions, dataset
  stats, and the high-risk customer watchlist.
- **Dashboard UI** (`templates/`, `static/`) with four views:
  - **Overview** — churn rate, tenure, charges, and breakdowns by contract
    type and internet service.
  - **Predict** — enter a customer profile and get a live churn probability,
    risk gauge, and recommendation.
  - **Watchlist** — the 15 customers currently at highest churn risk.
  - **Model** — accuracy / precision / recall / F1 / ROC-AUC, confusion
    matrix, and top predictive features.

## Requirements

- Windows 10/11
- [Python 3.10+](https://www.python.org/downloads/) installed and added to PATH
  (the Windows installer has a checkbox for this — make sure it's ticked)

## How to run (Windows)

1. Unzip this folder anywhere on your computer.
2. Double-click **`start.bat`**.

The script will automatically:
1. Create a virtual environment (`venv/`)
2. Install all required Python packages
3. Generate the training dataset (first run only)
4. Train the machine learning model (first run only)
5. Launch the web server and open the dashboard in your browser at
   **http://127.0.0.1:5000**

To stop the server, close the console window or press `Ctrl+C` in it.

To retrain the model on a fresh dataset, delete the `model/churn_model.pkl`
and `model/metadata.json` files (and optionally `data/customer_churn.csv`),
then run `start.bat` again.

## How to run (Mac/Linux, manual)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python data/generate_data.py
python model/train_model.py
python app.py
```

Then open http://127.0.0.1:5000 in your browser.

## Project structure

```
churn_project/
├── start.bat                 # one-click Windows launcher
├── requirements.txt
├── app.py                    # Flask app + REST API
├── data/
│   ├── generate_data.py      # synthetic dataset generator
│   └── customer_churn.csv    # generated on first run
├── model/
│   ├── train_model.py        # trains & evaluates models
│   ├── churn_model.pkl       # trained model (generated)
│   └── metadata.json         # metrics & feature importance (generated)
├── templates/
│   └── index.html            # dashboard markup
└── static/
    ├── css/style.css         # dashboard styling
    └── js/app.js              # dashboard interactivity
```

## Requirements covered (per project brief)

- Customer dataset ingestion ✔ (`data/generate_data.py`)
- Data cleaning and preprocessing ✔ (`ColumnTransformer` in `train_model.py`)
- Feature engineering ✔ (numeric scaling + one-hot encoding)
- Exploratory data analysis ✔ (Overview tab: churn-by-contract,
  churn-by-internet-service, tenure distribution)
- Machine learning model training ✔ (RandomForest / GradientBoosting /
  LogisticRegression, best model auto-selected)
- Model evaluation using accuracy and recall metrics ✔ (Model tab)
- Prediction of high-risk customers ✔ (Predict + Watchlist tabs)
- Visualization of churn factors ✔ (feature importance, breakdown charts)
- Model documentation ✔ (this README)
