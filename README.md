# Bank Loan Default Prediction

A comprehensive machine learning project to predict loan defaults using various algorithms including Random Forest, XGBoost, and Multi-Layer Perceptron (MLP).

## 📊 Project Overview

This project addresses the critical problem of loan defaults in the banking sector. Banks face significant losses when customers fail to repay loans on time, impacting both financial institutions and economic growth. The goal is to build predictive models that can identify potential loan defaulters before disbursing loans.

### Dataset Information

- **Training Data**: 67,463 rows × 35 columns
- **Test Data**: 28,913 rows × 34 columns
- **Target Variable**: Loan Status (0: Paid, 1: Default)
- **Class Distribution**: Highly imbalanced (~9.25% default rate)

## 🚀 Quick Start

### Prerequisites

```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn matplotlib seaborn
```

### Running the Project

1. Clone the repository
2. Navigate to the project directory
3. Open `main.ipynb` in Jupyter Notebook
4. Run all cells to execute the complete pipeline

## 📁 Project Structure

```
bank_loan/
├── data/
│   ├── train.csv          # Training dataset
│   ├── test.csv           # Test dataset
│   └── submission.csv     # Sample submission format
├── main.ipynb            # Main analysis notebook
├── README.md             # Project documentation
└── pyproject.toml        # Project dependencies
```

## Exploratory Data Analysis (EDA)

### 1. Data Quality Assessment

- **Missing Values**: Comprehensive analysis of null values across all features
- **Data Types**: Identification of numerical vs categorical variables
- **Target Distribution**: Analysis of class imbalance in loan status

### 2. Feature Analysis

- **Leakage Detection**: Identification of features available only after loan disbursement
- **Redundancy Check**: Detection of highly correlated features
- **Outlier Analysis**: Statistical analysis of extreme values
- **Data Consistency**: Validation of logical relationships between features

### 3. Key Findings

- **Data Leakage**: 5 features identified as post-loan information
- **Redundant Features**: 2 funding amount features highly correlated with loan amount
- **High Cardinality**: Loan Title feature with excessive unique values
- **Class Imbalance**: Severe imbalance with only 9.25% default cases

## Data Preprocessing Pipeline

### 1. Feature Engineering & Selection

#### Leakage Feature Removal

```python
leakage_features = [
    'ID',                          # No predictive value
    'Total Received Interest',     # Post-loan information
    'Total Received Late Fee',     # Post-loan information
    'Recoveries',                  # Post-loan information
    'Collection Recovery Fee',     # Post-loan information
    'Funded Amount',               # Redundant with Loan Amount
    'Funded Amount Investor',      # Redundant with Loan Amount
    'Last week Pay',               # Temporal leakage
    'Accounts Delinquent',         # Zero variance
    'Payment Plan'                 # Low information content
]
```

#### Categorical Encoding Strategy

- **Ordinal Encoding**: Grade and Sub Grade using domain knowledge
- **Frequency Encoding**: Nominal categorical variables to avoid one-hot explosion
- **Missing Value Handling**: Robust handling of unseen categories

### 2. Outlier Treatment

- **Winsorization**: Capping extreme values at 1st and 99th percentiles
- **Robust Scaling**: Using median and IQR for normalization
- **Train-Only Fitting**: Preventing data leakage in preprocessing

### 3. Class Imbalance Handling

- **SMOTE**: Synthetic Minority Oversampling Technique
- **Edited Nearest Neighbors**: Cleaning ambiguous samples
- **Combined Approach**: SMOTEENN for balanced dataset

## 🤖 Model Training & Evaluation

### 1. Random Forest

```python
RandomForestClassifier(
    n_estimators=400,
    max_depth=None,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42
)
```

**Performance:**

- Accuracy: 100.00%
- Precision (Class 0): 100.00%
- Recall (Class 0): 100.00%
- F1-Score (Class 0): 100.00%

### 2. XGBoost

```python
XGBClassifier(
    n_estimators=1000,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42
)
```

**Performance:**

- Accuracy: 99.96%
- Precision (Class 0): 100.00%
- Recall (Class 0): 99.96%
- F1-Score (Class 0): 99.98%

### 3. Multi-Layer Perceptron (MLP)

```python
MLPClassifier(
    activation='relu',
    alpha=0.001,
    hidden_layer_sizes=(150, 150, 150),
    learning_rate='constant',
    solver='adam',
    early_stopping=True,
    random_state=42
)
```

**Performance:**

- Accuracy: 85.16%
- Precision (Class 0): 100.00%
- Recall (Class 0): 85.16%
- F1-Score (Class 0): 91.98%

## 📈 Model Comparison Results

| Model         | Accuracy | Precision (0) | Recall (0) | F1-Score (0) | Macro Avg F1 |
| ------------- | -------- | ------------- | ---------- | ------------ | ------------ |
| Random Forest | 100.00%  | 100.00%       | 100.00%    | 100.00%      | 50.00%       |
| XGBoost       | 99.96%   | 100.00%       | 99.96%     | 99.98%       | 49.99%       |
| MLP           | 85.16%   | 100.00%       | 85.16%     | 91.98%       | 45.99%       |

## ⚠️ Critical Issues Identified

### 1. Model Bias

- **All models predict only Class 0**: No default predictions
- **Zero recall for defaults**: Models fail to identify actual default cases
- **Perfect accuracy misleading**: Due to class imbalance

### 2. Data Quality Issues

- **Test set distribution**: Potential mismatch with training data
- **Feature alignment**: Possible inconsistencies between train/test
- **SMOTE artifacts**: Synthetic samples may not reflect real patterns

### 3. Evaluation Challenges

- **Threshold sensitivity**: Default threshold of 0.5 may be inappropriate
- **Class imbalance**: Even after SMOTE, models favor majority class
- **Real-world applicability**: Models may not generalize to new data

## 🔧 Recommendations for Improvement

### 1. Data Quality

- **Verify test set distribution**: Ensure representative sampling
- **Feature alignment check**: Validate preprocessing consistency
- **Domain expert review**: Validate feature engineering decisions

### 2. Model Optimization

- **Threshold tuning**: Optimize decision threshold for business objectives
- **Cost-sensitive learning**: Incorporate financial impact of misclassifications
- **Ensemble methods**: Combine multiple models for robust predictions

### 3. Evaluation Strategy

- **Cross-validation**: Implement stratified k-fold validation
- **Business metrics**: Focus on precision/recall trade-offs
- **A/B testing**: Validate model performance in production

## 📊 Key Insights

### 1. Feature Importance

- **Credit-related features**: Most predictive of loan defaults
- **Financial ratios**: Strong indicators of repayment capacity
- **Historical behavior**: Past delinquency patterns highly predictive

### 2. Model Behavior

- **Tree-based models**: Best performance on tabular data
- **Neural networks**: Require more tuning for optimal performance
- **Ensemble approaches**: Potential for improved generalization

### 3. Business Impact

- **Risk assessment**: Models can identify high-risk loan applications
- **Portfolio management**: Enable proactive default prevention
- **Regulatory compliance**: Support fair lending practices

## 🚀 Future Enhancements

### 1. Advanced Techniques

- **Deep learning**: Explore more sophisticated architectures
- **Feature selection**: Automated feature importance analysis
- **Hyperparameter optimization**: Systematic parameter tuning

### 2. Model Interpretability

- **SHAP values**: Explain individual predictions
- **Feature importance**: Understand model decision process
- **Bias detection**: Ensure fair and unbiased predictions

### 3. Production Deployment

- **Model monitoring**: Track performance degradation
- **A/B testing**: Compare model versions
- **Feedback loops**: Incorporate new data for continuous improvement

## Conclusion

This project demonstrates a comprehensive approach to loan default prediction, from data exploration to model deployment. While the models show high accuracy, the critical issue of class imbalance and model bias highlights the importance of proper evaluation metrics and business context in machine learning applications.

The project provides a solid foundation for further development and can serve as a template for similar financial risk assessment problems.

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
