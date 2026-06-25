# House Prices - Advanced Regression Techniques

**Kaggle Competition Solution** | Predicting house prices with machine learning

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0+-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-Latest-green)
![Optuna](https://img.shields.io/badge/Optuna-HPO-purple)

## 📊 Competition Overview

This repository contains my solution to the [Kaggle House Prices Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview) - a classic regression challenge where the goal is to predict residential house prices based on 79 input features.

**Dataset:**
- **Training Set:** 1,460 houses with 80 features
- **Test Set:** 1,459 houses to predict
- **Target Variable:** SalePrice (ranging from ~$34K to $755K)

## 🎯 Approach

### 1. **Exploratory Data Analysis (EDA)**
- Distribution analysis of the target variable (log-transformed for normalization)
- Missing value identification and visualization
- Feature correlation analysis with SalePrice
- Identified 79 features: 36 numerical + 43 categorical

### 2. **Data Preprocessing**
**Numerical Features:**
- Median imputation for missing values
- StandardScaler normalization

**Categorical Features:**
- Mode (most frequent) imputation
- OrdinalEncoder transformation with unknown value handling

### 3. **Model Development**
- **Baseline Model:** XGBoost with default hyperparameters
- **Optimized Model:** Hyperparameter tuning using Optuna (60 trials)

**Key Parameters Tuned:**
- `n_estimators`: 200-800
- `learning_rate`: 0.01-0.1 (log scale)
- `max_depth`: 3-8
- `subsample`: 0.6-1.0
- `colsample_bytree`: 0.6-1.0
- `min_child_weight`: 1-10

### 4. **Cross-Validation**
- 5-Fold cross-validation for robust evaluation
- Metric: Negative Root Mean Squared Error (RMSE)

### 5. **Predictions & Submission**
- Log transformation of target for training
- Inverse transformation (expm1) for final predictions
- Generated submission files for both baseline and optimized models

## 📁 Project Structure

```
├── house_prices_analysis.ipynb          # Complete analysis & modeling notebook
├── submission_baseline.csv              # Baseline model predictions
├── submission_tuned.csv                 # Optimized model predictions
├── target_distribution.png              # Distribution visualizations
├── missing_values.png                   # Missing data analysis
├── train.csv                            # Training dataset
├── test.csv                             # Test dataset
├── README.md                            # This file
└── requirements.txt                     # Python dependencies
```

## 🛠️ Technologies & Libraries

- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Modeling:** Scikit-Learn, XGBoost
- **Hyperparameter Optimization:** Optuna
- **Cross-Validation:** Scikit-Learn KFold

## 🚀 Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Running the Analysis
```bash
jupyter notebook house_prices_analysis.ipynb
```

The notebook is fully executable and includes:
1. Data loading and exploration
2. EDA visualizations
3. Feature preprocessing
4. Baseline model training
5. Hyperparameter optimization
6. Final predictions

## 📈 Key Results

- **Baseline Model CV RMSE:** ~0.12-0.13 (log scale)
- **Optimized Model CV RMSE:** Improved through Optuna tuning
- **Cross-Validation:** 5-fold strategy for robust evaluation

## 💡 Key Insights

1. **Log Transformation:** Critical for normalizing skewed SalePrice distribution
2. **Pipeline Architecture:** Scikit-Learn pipelines ensure consistent preprocessing
3. **XGBoost Advantages:** Handles mixed data types and captures non-linear relationships
4. **Hyperparameter Tuning:** Optuna efficiently explores high-dimensional parameter space

## 📝 Future Improvements

- [ ] Feature engineering (interaction terms, polynomial features)
- [ ] Ensemble methods combining multiple models
- [ ] Stacking with diverse base learners
- [ ] Advanced feature selection techniques
- [ ] Out-of-fold predictions for robust ensembling

## 📌 Kaggle Competition

Challenge Link: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview

This competition is excellent for learning:
- End-to-end machine learning pipelines
- Regression modeling best practices
- Data preprocessing strategies
- Hyperparameter optimization techniques

## 👨‍💻 Author

**Ayman Lakhnati**

- GitHub: [@AymanLakhnati](https://github.com/AymanLakhnati)
- LinkedIn: [Ayman Lakhnati](https://linkedin.com/in/ayman-lakhnati)

## 📄 License

This project is open source and available for educational purposes.

---

**⭐ If you found this helpful, please consider giving it a star!**
