# EstateIQ — House Price Prediction

An end-to-end Machine Learning project that predicts house prices using property features. Built with Python, Scikit-learn and Streamlit, featuring an interactive web application with a premium dark interface.

<img width="1917" height="918" alt="Screenshot 2026-12-23 092943" src="https://github.com/user-attachments/assets/9807b51b-4beb-45a4-910c-f1d71265598e" />
<img width="1882" height="826" alt="Screenshot 2026-12-23 092957" src="https://github.com/user-attachments/assets/061cb455-1996-482c-9c60-686a51b437ba" />
<img width="1502" height="802" alt="image" src="https://github.com/user-attachments/assets/81716792-fd45-4638-a2ae-43fe2ec0b969" />


## Project Overview

EstateIQ uses historical housing data to train a machine learning model that estimates property prices based on characteristics such as area, bedrooms, bathrooms, stories, parking and furnishing status.

The project covers the complete machine learning workflow, from data exploration and preprocessing to model evaluation and interactive deployment.

## Features

- Exploratory Data Analysis (EDA)
- Data cleaning and preprocessing
- Categorical feature encoding
- Data visualization
- Multiple regression model comparisons
- Ridge and Lasso regularization
- Multicollinearity analysis using VIF
- K-Fold Cross-Validation
- Log transformation for improved model performance
- Model diagnostics and residual analysis
- Interactive Streamlit web application
- Saved model using Joblib

## Machine Learning Model

Models explored:
- Linear Regression
- Random Forest Regression
- Ridge Regression
- Lasso Regression
- Log-Transformed Linear Regression

**Final Selected Model:** Log-Transformed Linear Regression

### Model Performance

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 960,123.17 |
| R² Score | 0.6581 |
| Cross-Validation Mean R² | 0.6474 |

The final model was selected after comparing model performance and evaluating it using shuffled 5-fold cross-validation.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Statsmodels
- Streamlit
- Joblib
- VS Code

## Project Structure

```text
EstateIQ/
│
├── Housing.csv
├── RealDataAnalysis.py
├── Visualization.py
├── DataPreprocessing.py
├── ModelTraining.py
├── ModelImprovement.py
├── ModelComparison.py
├── CrossValidation.py
├── LogTransformation.py
├── CompareCrossValidation.py
├── ModelDiagnostics.py
├── SaveFinalModel.py
├── house_price_model.pkl
├── app.py
└── README.md
```

## Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd EstateIQ
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels streamlit joblib
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## Application

EstateIQ provides an interactive interface where users can enter property details and receive a machine learning-based price estimate.

## Disclaimer

This project is developed for educational and portfolio purposes. Predictions are based on the historical dataset used for training and should not be considered verified real-estate market valuations. The dataset's currency and geographical market applicability have not been independently verified.

## Author

**Sanchit Patil**

Second-Year AI Analytics Student

Interested in Machine Learning, Data Analytics and Python Development.

---

*Built as a hands-on Machine Learning project to develop practical skills in data analysis, model training, evaluation and application development.*
