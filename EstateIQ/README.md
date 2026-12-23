# EstateIQ – House Price Prediction

EstateIQ is a machine learning project that predicts house prices using property features such as area, bedrooms, bathrooms, parking, and furnishing status.

## Features

- Real-world housing dataset with 545 records.
- Data cleaning and preprocessing.
- Exploratory data analysis and visualization.
- Linear Regression, Ridge, Lasso, and Random Forest comparison.
- Log transformation to improve model performance.
- Cross-validation and model diagnostics.
- Interactive web application built with Streamlit.

## Final Model

**Log-Transformed Linear Regression**

| Metric | Result |
|---|---:|
| MAE | 960,123.17 |
| Test R² Score | 0.6581 |
| Average Cross-Validation R² | 0.6474 |

## Technologies Used

Python, Pandas, NumPy, Matplotlib, Scikit-learn, Statsmodels, Joblib, Streamlit.

## Run Locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Disclaimer

This model is an educational machine learning project. Its predictions are based on the supplied dataset and should not be treated as verified real-estate valuations.
