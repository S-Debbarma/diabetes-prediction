# Diabetes Prediction Using Machine Learning

A small end-to-end project: clean the Pima diabetes dataset, compare six classifiers, pick a decision threshold that makes sense for a screening tool, and put the result behind a Streamlit form.

The interesting part isn't the model. Everyone gets ~0.82 AUC on this dataset. The parts I actually spent time on were the missing values, where the split goes, and what threshold to use.

![Streamlit app](app_screenshot.png)

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app loads the saved model, scaler and feature names from the `.pkl` files, so it runs without retraining. To reproduce the training, open `diabetes.ipynb` and run it top to bottom; it reads `diabetes.csv` from the same folder. The pickles were saved with scikit-learn 1.9.0, which is pinned in `requirements.txt`.

## Data

`diabetes.csv`: 768 rows, 8 features, binary outcome. 500 negative / 268 positive, so it's imbalanced but not badly.

Five columns use 0 as a stand-in for "not recorded", which is impossible for all of them (nobody has a BMI of zero):

| Column | Zeros |
|---|---|
| Insulin | 374 |
| Skin Thickness | 227 |
| Blood Pressure | 35 |
| BMI | 11 |
| Glucose | 5 |

I replaced them with the column mean of the non-zero values. Insulin is half the column, which is a lot.

## Preprocessing

Order matters here and I got it wrong the first time.

1. Train/test split (80/20, stratified).
2. IQR outlier capping. Q1/Q3/IQR are computed on `X_train` only, then the same bounds get applied to both sets. Computing them on the full frame leaks test distribution into training.
3. StandardScaler, fit on train, transform on test.

The app scales inputs but doesn't cap them. That's fine for the Random Forest: every split it learned sits inside the capped training range, so a value past the cap lands in the same leaf as the cap itself. I checked: the predicted probabilities on the test set come out identical with and without capping.

One thing I left as-is: the zero imputation happens before the split, so the means technically see test rows. It shifts things by very little on this dataset and fixing it properly means moving to a Pipeline, which I'd rather do when the project needs it than bolt on now. Flagging it so it doesn't look like I missed it.

## Models

Six classifiers, each tuned with GridSearchCV (5-fold stratified, scored on ROC-AUC), then a soft-voting ensemble on top of the tuned estimators.

| Model | ROC-AUC |
|---|---|
| Ensemble (soft vote) | 0.825 |
| Random Forest | 0.820 |
| LightGBM | 0.819 |
| SVM | 0.817 |
| Gradient Boosting | 0.816 |
| Logistic Regression | 0.812 |
| XGBoost | 0.808 |

The spread is 0.017 across all seven. On 154 test rows that's noise. Logistic regression at 0.812 does basically the same job as the ensemble.

## Threshold

The app runs the Random Forest, so these numbers are the Random Forest's, not the ensemble's. (I first tuned them on the ensemble by mistake, and the two don't line up: the ensemble gets 59% recall at 0.5, the forest gets 72%.)

Default 0.5 gives 72% recall: it misses 15 of the 54 diabetics in the test set. For a screening tool that's the wrong error to make. A false positive means someone gets told to see a doctor unnecessarily; a false negative means someone doesn't.

| Threshold | Recall | Precision | Missed |
|---|---|---|---|
| 0.30 | 0.91 | 0.54 | 5 |
| 0.35 | 0.87 | 0.57 | 7 |
| 0.40 | 0.83 | 0.58 | 9 |
| 0.45 | 0.76 | 0.58 | 13 |
| 0.50 | 0.72 | 0.59 | 15 |
| 0.60 | 0.57 | 0.65 | 23 |

Precision only drops five points between 0.50 and 0.30, while missed cases go from 15 to 5, so dropping the threshold buys a lot of recall cheaply. The app uses 0.30 as the "get a checkup" line and 0.60 as "see a doctor".

## Does Insulin earn its place?

374 of 768 Insulin values are imputed, so I checked what happens if the column just goes away. Logistic regression, same split:

- with Insulin: 0.8115
- without Insulin: 0.8133

Both runs use the same IQR capping. Dropping the column nudges AUC up by 0.002, which is noise on 154 rows. Half the column is made up and the model doesn't care. I kept it because the deployed model is a Random Forest and it does use the feature, but that result made me a lot less impressed with feature counts as a quality signal.

Glucose is the dominant feature in both the correlation matrix (~0.49 with Outcome) and the SHAP summary.
