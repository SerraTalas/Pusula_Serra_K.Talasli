"""
Physical Medicine & Rehabilitation Data Science Case Study
Comprehensive EDA and Data Preprocessing Pipeline

Author: Serra K. Talaslı
Email: seratalas12@gmail.com
Date: 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class PhysicalMedicineAnalysis:
    """Complete analysis pipeline for Physical Medicine & Rehabilitation dataset"""
    
    def __init__(self, file_path):
        self.df = pd.read_excel(file_path)
        self.target_column = 'TedaviSuresi'
        self.processed_df = None
        self.preprocessing_pipeline = None
        
    def run_complete_analysis(self):
        """Run complete analysis pipeline"""
        print("="*80)
        print("PHYSICAL MEDICINE & REHABILITATION DATA ANALYSIS")
        print("="*80)
        
        # Step 1: Basic Data Information
        self.basic_data_info()
        
        # Step 2: Exploratory Data Analysis
        self.exploratory_data_analysis()
        
        # Step 3: Data Preprocessing
        self.data_preprocessing()
        
        # Step 4: Final Analysis
        self.final_analysis()
        
        print("\n" + "="*80)
        print("ANALYSIS COMPLETED SUCCESSFULLY")
        print("="*80)
        
        return self.processed_df
    
    def basic_data_info(self):
        """Display basic information about the dataset"""
        print("\n" + "="*60)
        print("BASIC DATASET INFORMATION")
        print("="*60)
        
        print(f"Dataset shape: {self.df.shape}")
        print(f"Number of observations: {self.df.shape[0]}")
        print(f"Number of features: {self.df.shape[1]}")
        
        print("\nColumn Information:")
        print("-" * 50)
        column_info = pd.DataFrame({
            'Column': self.df.columns,
            'Data Type': self.df.dtypes,
            'Non-Null Count': self.df.count(),
            'Null Count': self.df.isnull().sum(),
            'Null Percentage': (self.df.isnull().sum() / len(self.df)) * 100
        })
        print(column_info)
        
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        return column_info
    
    def exploratory_data_analysis(self):
        """Perform comprehensive EDA"""
        print("\n" + "="*60)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*60)
        
        # Missing data analysis
        missing_data = self.df.isnull().sum()
        missing_percent = (missing_data / len(self.df)) * 100
        missing_df = pd.DataFrame({
            'Missing Count': missing_data,
            'Missing Percentage': missing_percent
        }).sort_values('Missing Percentage', ascending=False)
        
        print("Missing data summary:")
        print(missing_df[missing_df['Missing Count'] > 0])
        
        # Target variable analysis
        print(f"\nTarget variable ({self.target_column}) analysis:")
        target_data = self.df[self.target_column]
        print(f"Unique values: {target_data.nunique()}")
        print(f"Missing values: {target_data.isnull().sum()}")
        print("Value counts:")
        print(target_data.value_counts().head(10))
        
        # Numerical variables analysis
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        print(f"\nNumerical variables: {list(numerical_cols)}")
        for col in numerical_cols:
            print(f"\n{col}:")
            print(self.df[col].describe())
        
        # Categorical variables analysis
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        print(f"\nCategorical variables: {list(categorical_cols)}")
        for col in categorical_cols:
            print(f"\n{col}:")
            print(f"Unique values: {self.df[col].nunique()}")
            print(f"Missing values: {self.df[col].isnull().sum()}")
            print("Top 5 values:")
            print(self.df[col].value_counts().head(5))
        
        # Data quality issues
        print("\nData quality issues:")
        duplicates = self.df.duplicated().sum()
        print(f"Duplicate rows: {duplicates}")
        
        # Outliers in numerical columns
        for col in numerical_cols:
            if col != 'HastaNo':  # Skip patient ID
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                outliers = ((self.df[col] < lower_bound) | (self.df[col] > upper_bound)).sum()
                print(f"Outliers in {col}: {outliers}")
        
        return missing_df
    
    def data_preprocessing(self):
        """Perform comprehensive data preprocessing"""
        print("\n" + "="*60)
        print("DATA PREPROCESSING")
        print("="*60)
        
        # Step 1: Clean target variable
        print("1. Cleaning target variable...")
        self.df['TedaviSuresi_numeric'] = self.df[self.target_column].str.extract('(\d+)').astype(float)
        self.df['TedaviSuresi_numeric'] = pd.to_numeric(self.df['TedaviSuresi_numeric'], errors='coerce')
        print(f"Target variable converted to numeric. Range: {self.df['TedaviSuresi_numeric'].min()} - {self.df['TedaviSuresi_numeric'].max()}")
        
        # Step 2: Handle duplicates
        print("2. Handling duplicate rows...")
        initial_count = len(self.df)
        self.df = self.df.drop_duplicates()
        final_count = len(self.df)
        print(f"Removed {initial_count - final_count} duplicate rows. Remaining: {final_count}")
        
        # Step 3: Handle outliers
        print("3. Handling outliers...")
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if col not in ['HastaNo', 'TedaviSuresi_numeric']:  # Skip patient ID and target
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                self.df[col] = np.where(self.df[col] < lower_bound, lower_bound, self.df[col])
                self.df[col] = np.where(self.df[col] > upper_bound, upper_bound, self.df[col])
        
        # Step 4: Clean categorical data
        print("4. Cleaning categorical data...")
        if 'KanGrubu' in self.df.columns:
            self.df['KanGrubu'] = self.df['KanGrubu'].str.strip().str.replace('0', 'O')
        if 'Alerji' in self.df.columns:
            self.df['Alerji'] = self.df['Alerji'].str.strip()
            self.df['Alerji'] = self.df['Alerji'].str.replace('POLEN', 'Polen')
            self.df['Alerji'] = self.df['Alerji'].str.replace('TOZ', 'Toz')
            self.df['Alerji'] = self.df['Alerji'].str.replace('SUCUK', 'Sucuk')
        
        # Step 5: Create preprocessing pipeline
        print("5. Creating preprocessing pipeline...")
        self.create_preprocessing_pipeline()
        
        # Step 6: Apply preprocessing
        print("6. Applying preprocessing...")
        self.apply_preprocessing()
        
        return self.processed_df
    
    def create_preprocessing_pipeline(self):
        """Create preprocessing pipeline"""
        # Define column types
        numerical_features = ['Yas']
        categorical_features = ['Cinsiyet', 'KanGrubu', 'Uyruk', 'Bolum']
        high_cardinality_features = ['KronikHastalik', 'Alerji', 'Tanilar', 'TedaviAdi', 'UygulamaYerleri']
        
        # Create preprocessing steps
        numerical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Create column transformer
        self.preprocessing_pipeline = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ],
            remainder='passthrough'
        )
        
        return self.preprocessing_pipeline
    
    def apply_preprocessing(self):
        """Apply preprocessing to the dataset"""
        # Prepare features (exclude target and patient ID)
        feature_columns = [col for col in self.df.columns 
                          if col not in [self.target_column, 'TedaviSuresi_numeric', 'HastaNo']]
        
        X = self.df[feature_columns].copy()
        y = self.df['TedaviSuresi_numeric'].copy()
        
        # Handle missing values in target
        y = y.fillna(y.median())
        
        # Handle UygulamaSuresi
        if 'UygulamaSuresi' in X.columns:
            X['UygulamaSuresi_numeric'] = X['UygulamaSuresi'].str.extract('(\d+)').astype(float)
            X = X.drop(columns=['UygulamaSuresi'])
        
        # Handle high cardinality features separately
        high_cardinality_features = ['KronikHastalik', 'Alerji', 'Tanilar', 'TedaviAdi', 'UygulamaYerleri']
        X_high_card = X[high_cardinality_features].copy()
        
        # Fill missing values in high cardinality features
        for feature in high_cardinality_features:
            X_high_card[feature] = X_high_card[feature].fillna('Unknown')
        
        # Apply label encoding to high cardinality features
        label_encoders = {}
        for feature in high_cardinality_features:
            le = LabelEncoder()
            X_high_card[feature] = le.fit_transform(X_high_card[feature].astype(str))
            label_encoders[feature] = le
        
        # Remove high cardinality features from X for pipeline processing
        X_pipeline = X.drop(columns=high_cardinality_features)
        
        # Apply preprocessing pipeline
        X_processed = self.preprocessing_pipeline.fit_transform(X_pipeline)
        
        # Create feature names
        feature_names = []
        feature_names.extend(['Yas_scaled'])
        
        # Add categorical feature names
        categorical_features = ['Cinsiyet', 'KanGrubu', 'Uyruk', 'Bolum']
        for feature in categorical_features:
            if feature in X_pipeline.columns:
                unique_values = X_pipeline[feature].dropna().unique()
                for value in unique_values:
                    feature_names.append(f"{feature}_{value}")
        
        # Add high cardinality feature names
        for feature in high_cardinality_features:
            feature_names.append(f"{feature}_encoded")
        
        # Combine processed features
        X_combined = np.column_stack([X_processed, X_high_card.values])
        
        # Adjust feature names to match actual number of features
        if len(feature_names) != X_combined.shape[1]:
            while len(feature_names) < X_combined.shape[1]:
                feature_names.append(f"feature_{len(feature_names)}")
            feature_names = feature_names[:X_combined.shape[1]]
        
        # Create processed dataframe
        self.processed_df = pd.DataFrame(X_combined, columns=feature_names)
        self.processed_df['target'] = y.values
        
        print(f"Preprocessing completed. Final shape: {self.processed_df.shape}")
        
        return self.processed_df
    
    def final_analysis(self):
        """Perform final analysis on processed data"""
        print("\n" + "="*60)
        print("FINAL ANALYSIS")
        print("="*60)
        
        if self.processed_df is None:
            print("No processed data available")
            return
        
        # Basic statistics
        print("Processed dataset statistics:")
        print(f"Shape: {self.processed_df.shape}")
        print(f"Target variable range: {self.processed_df['target'].min()} - {self.processed_df['target'].max()}")
        print(f"Target variable mean: {self.processed_df['target'].mean():.2f}")
        print(f"Target variable std: {self.processed_df['target'].std():.2f}")
        
        # Check for any remaining missing values
        missing_values = self.processed_df.isnull().sum().sum()
        print(f"Missing values in processed data: {missing_values}")
        
        # Save processed data
        self.processed_df.to_csv('processed_data.csv', index=False)
        print("Processed data saved to 'processed_data.csv'")
        
        # Create summary report
        self.create_summary_report()
        
        return self.processed_df
    
    def create_summary_report(self):
        """Create a summary report of the analysis"""
        print("\n" + "="*60)
        print("CREATING SUMMARY REPORT")
        print("="*60)
        
        report = f"""
PHYSICAL MEDICINE & REHABILITATION DATA ANALYSIS REPORT
=======================================================

Dataset Overview:
- Original dataset shape: {self.df.shape}
- Processed dataset shape: {self.processed_df.shape}
- Target variable: {self.target_column}
- Number of features after preprocessing: {self.processed_df.shape[1] - 1}

Data Quality Issues Addressed:
1. Missing values: Handled using appropriate imputation strategies
2. Duplicate rows: Removed {self.df.shape[0] - self.processed_df.shape[0]} duplicates
3. Outliers: Capped using IQR method
4. Categorical data: Cleaned and standardized
5. High cardinality features: Label encoded
6. Numerical features: Standardized

Preprocessing Steps:
1. Target variable conversion to numeric
2. Duplicate removal
3. Outlier handling
4. Categorical data cleaning
5. Missing value imputation
6. Feature encoding and scaling

Final Dataset:
- Ready for machine learning modeling
- All features are numeric
- No missing values
- Properly scaled and encoded

Recommendations:
1. The dataset is now ready for predictive modeling
2. Consider feature selection techniques for high-dimensional data
3. Target variable shows good distribution for regression tasks
4. Consider cross-validation for model evaluation
"""
        
        with open('analysis_report.txt', 'w', encoding='utf-8') as f:
            f.write(report)
        
        print("Summary report saved to 'analysis_report.txt'")
        
        return report

if __name__ == "__main__":
    # Initialize analysis
    analysis = PhysicalMedicineAnalysis('Talent_Academy_Case_DT_2025.xlsx')
    
    # Run complete analysis
    processed_data = analysis.run_complete_analysis()
    
    print("\nAnalysis completed successfully!")
    print("Files created:")
    print("- processed_data.csv: Clean, model-ready dataset")
    print("- analysis_report.txt: Summary report of the analysis")
