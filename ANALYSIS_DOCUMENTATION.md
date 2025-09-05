# Physical Medicine & Rehabilitation Data Analysis Documentation

**Author:** Serra K. Talaslı  
**Email:** seratalas12@gmail.com  
**Date:** 2025

## Executive Summary

This document provides a comprehensive analysis of the Physical Medicine & Rehabilitation dataset containing 2,235 observations and 13 features. The analysis focused on exploratory data analysis (EDA) and data preprocessing to prepare the dataset for predictive modeling, with the target variable being `TedaviSuresi` (Treatment Duration).

## Dataset Overview

### Original Dataset Characteristics
- **Total Observations:** 2,235
- **Total Features:** 13
- **Target Variable:** TedaviSuresi (Treatment Duration in sessions)
- **Data Types:** Mixed (numerical and categorical)

### Column Descriptions
1. **HastaNo** - Patient ID (anonymized)
2. **Yas** - Age (numerical)
3. **Cinsiyet** - Gender (categorical: Kadın/Erkek)
4. **KanGrubu** - Blood Type (categorical: 8 types)
5. **Uyruk** - Nationality (categorical: 5 countries)
6. **KronikHastalik** - Chronic Conditions (categorical: 220 unique values)
7. **Bolum** - Department/Clinic (categorical: 10 departments)
8. **Alerji** - Allergies (categorical: 38 unique values)
9. **Tanilar** - Diagnoses (categorical: 367 unique values)
10. **TedaviAdi** - Treatment Name (categorical: 244 unique values)
11. **TedaviSuresi** - Treatment Duration (target variable)
12. **UygulamaYerleri** - Application Sites (categorical: 37 unique values)
13. **UygulamaSuresi** - Application Duration (categorical: 10 unique values)

## Key Findings from Exploratory Data Analysis

### Missing Data Analysis
The dataset contained significant missing values across several features:

| Feature | Missing Count | Missing Percentage |
|---------|---------------|-------------------|
| Alerji | 944 | 42.24% |
| KanGrubu | 675 | 30.20% |
| KronikHastalik | 611 | 27.34% |
| UygulamaYerleri | 221 | 9.89% |
| Cinsiyet | 169 | 7.56% |
| Tanilar | 75 | 3.36% |
| Bolum | 11 | 0.49% |

### Target Variable Analysis
- **Range:** 1-37 sessions
- **Most Common:** 15 sessions (1,670 occurrences, 74.7%)
- **Distribution:** Right-skewed with most treatments lasting 10-20 sessions
- **Mean:** 14.23 sessions
- **Standard Deviation:** 4.15 sessions

### Data Quality Issues Identified
1. **Duplicate Rows:** 928 duplicate entries (41.5% of dataset)
2. **Outliers:** 41 outliers in age variable
3. **Inconsistent Categorical Data:** Variations in spelling and formatting
4. **Mixed Data Types:** Some numerical data stored as text

### Categorical Variable Insights
- **Gender Distribution:** 61.7% female, 38.3% male
- **Blood Type:** O Rh+ most common (37.1%), followed by A Rh+ (34.6%)
- **Nationality:** 97.2% Turkish patients
- **Department:** 91.5% from Physical Medicine & Rehabilitation
- **Most Common Diagnosis:** Dorsal pain in lumbar region (149 cases)
- **Most Common Treatment:** Dorsalji - Boyun+trapez (231 cases)

## Data Preprocessing Pipeline

### 1. Target Variable Cleaning
- Extracted numeric values from treatment duration strings
- Converted to continuous numerical variable
- Range: 1.0 - 37.0 sessions

### 2. Duplicate Handling
- Removed 928 duplicate rows
- Final dataset: 1,307 observations

### 3. Outlier Treatment
- Applied IQR method for outlier detection
- Capped outliers instead of removing them
- Preserved data integrity while reducing extreme values

### 4. Categorical Data Standardization
- Standardized blood group notation (0 → O)
- Unified allergy naming conventions
- Cleaned and trimmed all categorical strings

### 5. Missing Value Imputation
- **Numerical Features:** Median imputation
- **Categorical Features:** Most frequent imputation
- **High Cardinality Features:** 'Unknown' category for missing values

### 6. Feature Encoding
- **Low Cardinality Categorical:** One-hot encoding
- **High Cardinality Categorical:** Label encoding
- **Numerical Features:** Standard scaling

### 7. Final Dataset Characteristics
- **Shape:** 1,307 × 33 (32 features + 1 target)
- **Missing Values:** 0
- **Data Types:** All numerical
- **Ready for Modeling:** Yes

## Technical Implementation

### Libraries Used
- **pandas:** Data manipulation and analysis
- **numpy:** Numerical computations
- **matplotlib/seaborn:** Data visualization
- **scikit-learn:** Preprocessing and pipeline creation

### Pipeline Architecture
The preprocessing pipeline was designed with modularity and reusability in mind:

```python
# Numerical preprocessing
numerical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

# High cardinality features handled separately
# with label encoding for memory efficiency
```

### Code Organization
- **main_analysis.py:** Complete analysis pipeline
- **eda_analysis.py:** Detailed exploratory data analysis
- **data_preprocessing.py:** Comprehensive preprocessing pipeline
- **data_exploration.py:** Initial data examination

## Model Readiness Assessment

### Strengths
1. **Clean Dataset:** No missing values, properly encoded
2. **Balanced Target:** Good distribution for regression tasks
3. **Rich Features:** Diverse categorical and numerical features
4. **Scaled Features:** All features properly normalized
5. **No Data Leakage:** Patient ID excluded from features

### Considerations for Modeling
1. **High Dimensionality:** 32 features may require feature selection
2. **Class Imbalance:** Target variable skewed toward 15 sessions
3. **Feature Engineering:** Consider creating interaction features
4. **Cross-Validation:** Essential for robust model evaluation

## Recommendations

### For Predictive Modeling
1. **Feature Selection:** Use techniques like Recursive Feature Elimination
2. **Model Selection:** Consider ensemble methods for better performance
3. **Validation Strategy:** Use stratified k-fold cross-validation
4. **Hyperparameter Tuning:** Grid search or random search optimization

### For Further Analysis
1. **Temporal Analysis:** If timestamps available, analyze treatment trends
2. **Clustering:** Group similar patients for personalized treatment
3. **Association Rules:** Find patterns in treatment combinations
4. **Survival Analysis:** Model treatment duration as time-to-event

## Files Generated

1. **processed_data.csv:** Clean, model-ready dataset
2. **analysis_report.txt:** Automated summary report
3. **ANALYSIS_DOCUMENTATION.md:** This comprehensive documentation
4. **README.md:** Project overview and setup instructions

## Conclusion

The Physical Medicine & Rehabilitation dataset has been successfully cleaned and preprocessed for predictive modeling. The analysis revealed important insights about patient demographics, treatment patterns, and data quality issues. The final dataset is ready for machine learning applications with proper feature engineering and model selection techniques.

The preprocessing pipeline is modular and reusable, making it suitable for similar datasets in the healthcare domain. The comprehensive documentation ensures reproducibility and facilitates future research and development.

---

*This analysis was conducted as part of a Data Science case study focusing on healthcare data preprocessing and exploratory analysis.*
