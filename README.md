# Physical Medicine & Rehabilitation Data Science Case Study

**Author:** Serra K. Talaslı  
**Email:** seratalas12@gmail.com
**Date:** 2025

## Project Overview

This project presents a comprehensive analysis of a Physical Medicine & Rehabilitation dataset containing 2,235 patient observations and 13 features. The primary objective is to conduct in-depth Exploratory Data Analysis (EDA) and prepare the data for predictive modeling, with the target variable being `TedaviSuresi` (Treatment Duration).

## Dataset Description

The dataset contains anonymized patient data from a physical medicine and rehabilitation center, including:

- **Patient Demographics:** Age, gender, nationality, blood type
- **Medical Information:** Chronic conditions, allergies, diagnoses
- **Treatment Details:** Treatment name, duration, application sites and duration
- **Department Information:** Clinic/department assignments

### Target Variable
- **TedaviSuresi:** Treatment duration in sessions (1-37 sessions)

## Project Structure

```
├── Talent_Academy_Case_DT_2025.xlsx    # Original dataset
├── main_analysis.py                     # Complete analysis pipeline
├── eda_analysis.py                      # Detailed EDA implementation
├── data_preprocessing.py                # Data preprocessing pipeline
├── data_exploration.py                  # Initial data examination
├── processed_data.csv                   # Clean, model-ready dataset
├── analysis_report.txt                  # Automated summary report
├── ANALYSIS_DOCUMENTATION.md            # Comprehensive documentation
└── README.md                           # This file
```

## Key Findings

### Data Quality Issues Addressed
- **Missing Values:** 42.2% missing in allergies, 30.2% in blood type
- **Duplicate Rows:** 928 duplicates removed (41.5% of dataset)
- **Outliers:** 41 outliers in age variable capped using IQR method
- **Data Inconsistencies:** Standardized categorical data formatting

### Target Variable Insights
- **Most Common Treatment Duration:** 15 sessions (74.7% of cases)
- **Range:** 1-37 sessions
- **Distribution:** Right-skewed with mean of 14.23 sessions
- **Standard Deviation:** 4.15 sessions

### Patient Demographics
- **Gender Distribution:** 61.7% female, 38.3% male
- **Age Range:** 2-92 years (mean: 47.3 years)
- **Nationality:** 97.2% Turkish patients
- **Blood Type:** O Rh+ most common (37.1%)

## Installation and Setup

### Prerequisites
- Python 3.7+
- Required packages (install via pip):

```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
```

### Quick Start

1. **Clone or download the repository**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the complete analysis:**
   ```bash
   python main_analysis.py
   ```

## Usage

### Running the Complete Analysis
```bash
python main_analysis.py
```
This will:
- Load and examine the dataset
- Perform comprehensive EDA
- Clean and preprocess the data
- Generate processed dataset and reports

### Running Individual Components

**Exploratory Data Analysis:**
```bash
python eda_analysis.py
```

**Data Preprocessing:**
```bash
python data_preprocessing.py
```

**Initial Data Exploration:**
```bash
python data_exploration.py
```

## Output Files

### Generated Datasets
- **processed_data.csv:** Clean, model-ready dataset (1,307 × 33)
  - All missing values handled
  - Categorical variables encoded
  - Numerical features scaled
  - Ready for machine learning

### Reports and Documentation
- **analysis_report.txt:** Automated summary of findings
- **ANALYSIS_DOCUMENTATION.md:** Comprehensive technical documentation
- **README.md:** Project overview and setup instructions

## Data Preprocessing Pipeline

### 1. Data Cleaning
- Target variable conversion to numeric
- Duplicate row removal
- Outlier capping using IQR method
- Categorical data standardization

### 2. Missing Value Handling
- **Numerical features:** Median imputation
- **Categorical features:** Most frequent imputation
- **High cardinality features:** 'Unknown' category

### 3. Feature Engineering
- **One-hot encoding:** Low cardinality categorical variables
- **Label encoding:** High cardinality categorical variables
- **Standard scaling:** Numerical features

### 4. Final Dataset
- **Shape:** 1,307 observations × 32 features + 1 target
- **Missing values:** 0
- **Data types:** All numerical
- **Model ready:** Yes

## Technical Implementation

### Key Libraries
- **pandas:** Data manipulation and analysis
- **numpy:** Numerical computations
- **matplotlib/seaborn:** Data visualization
- **scikit-learn:** Preprocessing and pipeline creation

### Pipeline Architecture
The preprocessing pipeline is modular and reusable:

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
```

## Model Readiness

The processed dataset is ready for predictive modeling with the following characteristics:

### Strengths
-  Clean dataset with no missing values
-  Properly encoded categorical variables
-  Scaled numerical features
-  Balanced target variable distribution
-  No data leakage (patient ID excluded)

### Considerations
-  High dimensionality (32 features) - consider feature selection
-  Target variable skewed toward 15 sessions
-  May benefit from feature engineering and interaction terms

## Recommendations for Modeling

1. **Feature Selection:** Use Recursive Feature Elimination or L1 regularization
2. **Model Selection:** Consider ensemble methods (Random Forest, XGBoost)
3. **Validation:** Use stratified k-fold cross-validation
4. **Hyperparameter Tuning:** Grid search or random search optimization

## Future Enhancements

1. **Feature Engineering:** Create interaction features between treatments and demographics
2. **Clustering Analysis:** Group similar patients for personalized treatment
3. **Time Series Analysis:** If temporal data available, analyze treatment trends
4. **Association Rules:** Find patterns in treatment combinations

## Contributing

This project was developed as part of a Data Science case study. For questions or suggestions, please contact the author.

## License

This project is for educational and research purposes.

---

*This analysis demonstrates comprehensive data science skills including exploratory data analysis, data preprocessing, and preparation for predictive modeling in the healthcare domain.*
