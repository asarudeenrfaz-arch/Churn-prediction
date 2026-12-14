# Customer Churn Prediction

An end-to-end machine learning project that predicts which telecom customers are likely to leave, so a business can act before they do. Built as a mini project for B.Tech Artificial Intelligence & Data Science.

## Highlights
- Exploratory data analysis of churn patterns (contract, tenure, charges)
- Leak-free preprocessing with scikit-learn `Pipeline` and `ColumnTransformer`
- Comparison of Logistic Regression, Random Forest and Gradient Boosting using stratified 5-fold cross-validation
- Hyperparameter tuning with GridSearchCV and an F1-optimised decision threshold
- Model interpretation using permutation feature importance
- Streamlit app for single-customer and batch CSV prediction

## Results

| Model (5-fold CV) | ROC-AUC | F1 (churn) |
|---|---|---|
| Logistic Regression | 0.7975 | 0.6411 |
| Gradient Boosting | 0.7893 | 0.5698 |
| Random Forest | 0.7617 | 0.5847 |

Test set (Logistic Regression, threshold 0.43): **ROC-AUC 0.777**, churn **recall 0.81**, churn precision 0.52.

> **Note:** These results come from a Telco-style *synthetic* dataset generated in `churn_prediction.py`. To reproduce on real data, download the IBM Telco Customer Churn dataset from Kaggle, place the CSV in this folder and set `USE_SYNTHETIC = False`.

### Exploratory analysis
![EDA](images/01_eda.png)

### Evaluation
![Evaluation](images/02_evaluation.png)

### Churn drivers
![Feature importance](images/03_feature_importance.png)

Contract type and tenure are the strongest churn drivers, followed by monthly charges and internet service type.

## Project structure
```
.
├── churn_prediction.py        # full pipeline: data, EDA, models, tuning, evaluation, save
├── churn_prediction.ipynb     # same pipeline as a step-by-step notebook
├── app.py                     # Streamlit web app
├── churn_model.joblib         # trained pipeline + decision threshold
├── model_comparison.csv
├── images/                    # generated charts
├── docs/                      # project report (docx) and presentation (pptx)
└── requirements.txt
```

## How to run
```bash
pip install -r requirements.txt
python churn_prediction.py      # trains the model, saves charts and churn_model.joblib
streamlit run app.py            # launches the web app
```
For the notebook, run Jupyter from the project root folder and open `churn_prediction.ipynb`.

## Tech stack
Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib, Streamlit

## Future work
XGBoost/LightGBM, SMOTE, SHAP explanations, cost-sensitive thresholding, drift monitoring.

## License
MIT
