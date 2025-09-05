import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class PhysicalMedicineEDA:
    """Comprehensive EDA class for Physical Medicine & Rehabilitation dataset"""
    
    def __init__(self, file_path):
        self.df = pd.read_excel(file_path)
        self.target_column = 'TedaviSuresi'
        
    def basic_info(self):
        """Display basic information about the dataset"""
        print("="*80)
        print("BASIC DATASET INFORMATION")
        print("="*80)
        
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
        
        return column_info
    
    def missing_data_analysis(self):
        """Analyze missing data patterns"""
        print("\n" + "="*80)
        print("MISSING DATA ANALYSIS")
        print("="*80)
        
        missing_data = self.df.isnull().sum()
        missing_percent = (missing_data / len(self.df)) * 100
        
        missing_df = pd.DataFrame({
            'Missing Count': missing_data,
            'Missing Percentage': missing_percent
        }).sort_values('Missing Percentage', ascending=False)
        
        print("Missing data summary:")
        print(missing_df[missing_df['Missing Count'] > 0])
        
        # Visualize missing data
        plt.figure(figsize=(12, 6))
        missing_df_plot = missing_df[missing_df['Missing Count'] > 0]
        if not missing_df_plot.empty:
            plt.subplot(1, 2, 1)
            missing_df_plot['Missing Count'].plot(kind='bar')
            plt.title('Missing Data Count by Column')
            plt.xticks(rotation=45)
            plt.ylabel('Count')
            
            plt.subplot(1, 2, 2)
            missing_df_plot['Missing Percentage'].plot(kind='bar', color='orange')
            plt.title('Missing Data Percentage by Column')
            plt.xticks(rotation=45)
            plt.ylabel('Percentage (%)')
            
            plt.tight_layout()
            plt.savefig('missing_data_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return missing_df
    
    def target_variable_analysis(self):
        """Analyze the target variable (TedaviSuresi)"""
        print("\n" + "="*80)
        print("TARGET VARIABLE ANALYSIS (TedaviSuresi)")
        print("="*80)
        
        target_data = self.df[self.target_column]
        
        print(f"Target variable: {self.target_column}")
        print(f"Data type: {target_data.dtype}")
        print(f"Unique values: {target_data.nunique()}")
        print(f"Missing values: {target_data.isnull().sum()}")
        
        print("\nValue counts:")
        print(target_data.value_counts().head(10))
        
        # Visualize target variable
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        target_data.value_counts().head(10).plot(kind='bar')
        plt.title('Top 10 Treatment Duration Values')
        plt.xlabel('Treatment Duration')
        plt.ylabel('Frequency')
        plt.xticks(rotation=45)
        
        plt.subplot(1, 3, 2)
        # Extract numeric values from treatment duration
        numeric_duration = target_data.str.extract('(\d+)').astype(float)
        if not numeric_duration.empty:
            numeric_duration.dropna().hist(bins=20)
            plt.title('Distribution of Numeric Treatment Duration')
            plt.xlabel('Duration (Sessions)')
            plt.ylabel('Frequency')
        
        plt.subplot(1, 3, 3)
        target_data.value_counts().plot(kind='pie', autopct='%1.1f%%')
        plt.title('Treatment Duration Distribution')
        plt.ylabel('')
        
        plt.tight_layout()
        plt.savefig('target_variable_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return target_data
    
    def categorical_analysis(self):
        """Analyze categorical variables"""
        print("\n" + "="*80)
        print("CATEGORICAL VARIABLES ANALYSIS")
        print("="*80)
        
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            print(f"\n{col}:")
            print("-" * 30)
            print(f"Unique values: {self.df[col].nunique()}")
            print(f"Missing values: {self.df[col].isnull().sum()}")
            print("Top 10 values:")
            print(self.df[col].value_counts().head(10))
        
        # Visualize categorical variables
        n_cats = len(categorical_cols)
        n_cols = 3
        n_rows = (n_cats + n_cols - 1) // n_cols
        
        plt.figure(figsize=(18, 6 * n_rows))
        
        for i, col in enumerate(categorical_cols):
            plt.subplot(n_rows, n_cols, i + 1)
            top_values = self.df[col].value_counts().head(10)
            top_values.plot(kind='bar')
            plt.title(f'{col} - Top 10 Values')
            plt.xticks(rotation=45)
            plt.ylabel('Count')
        
        plt.tight_layout()
        plt.savefig('categorical_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return categorical_cols
    
    def numerical_analysis(self):
        """Analyze numerical variables"""
        print("\n" + "="*80)
        print("NUMERICAL VARIABLES ANALYSIS")
        print("="*80)
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        
        print("Numerical columns:", list(numerical_cols))
        
        for col in numerical_cols:
            print(f"\n{col}:")
            print("-" * 30)
            print(self.df[col].describe())
            print(f"Missing values: {self.df[col].isnull().sum()}")
        
        # Visualize numerical variables
        n_nums = len(numerical_cols)
        if n_nums > 0:
            n_cols = 2
            n_rows = (n_nums + n_cols - 1) // n_cols
            
            plt.figure(figsize=(15, 5 * n_rows))
            
            for i, col in enumerate(numerical_cols):
                plt.subplot(n_rows, n_cols, i + 1)
                self.df[col].hist(bins=30)
                plt.title(f'{col} Distribution')
                plt.xlabel(col)
                plt.ylabel('Frequency')
            
            plt.tight_layout()
            plt.savefig('numerical_analysis.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return numerical_cols
    
    def correlation_analysis(self):
        """Analyze correlations between variables"""
        print("\n" + "="*80)
        print("CORRELATION ANALYSIS")
        print("="*80)
        
        # Create a copy for correlation analysis
        df_corr = self.df.copy()
        
        # Convert categorical variables to numeric for correlation
        categorical_cols = df_corr.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            df_corr[col] = pd.Categorical(df_corr[col]).codes
        
        # Calculate correlation matrix
        correlation_matrix = df_corr.corr()
        
        print("Correlation matrix:")
        print(correlation_matrix)
        
        # Visualize correlation matrix
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f')
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return correlation_matrix
    
    def data_quality_issues(self):
        """Identify data quality issues"""
        print("\n" + "="*80)
        print("DATA QUALITY ISSUES")
        print("="*80)
        
        issues = []
        
        # Check for duplicates
        duplicates = self.df.duplicated().sum()
        if duplicates > 0:
            issues.append(f"Found {duplicates} duplicate rows")
        
        # Check for inconsistent data types
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                # Check if numeric data is stored as text
                numeric_mask = pd.to_numeric(self.df[col], errors='coerce').notna()
                if numeric_mask.sum() > 0 and numeric_mask.sum() < len(self.df):
                    issues.append(f"Column '{col}' has mixed data types (numeric and text)")
        
        # Check for outliers in numerical columns
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = ((self.df[col] < lower_bound) | (self.df[col] > upper_bound)).sum()
            if outliers > 0:
                issues.append(f"Column '{col}' has {outliers} outliers")
        
        if issues:
            print("Identified data quality issues:")
            for issue in issues:
                print(f"- {issue}")
        else:
            print("No major data quality issues identified.")
        
        return issues
    
    def run_complete_eda(self):
        """Run complete EDA analysis"""
        print("STARTING COMPREHENSIVE EXPLORATORY DATA ANALYSIS")
        print("="*80)
        
        # Run all analysis methods
        basic_info = self.basic_info()
        missing_analysis = self.missing_data_analysis()
        target_analysis = self.target_variable_analysis()
        categorical_analysis = self.categorical_analysis()
        numerical_analysis = self.numerical_analysis()
        correlation_analysis = self.correlation_analysis()
        quality_issues = self.data_quality_issues()
        
        print("\n" + "="*80)
        print("EDA SUMMARY")
        print("="*80)
        print(f"Dataset contains {self.df.shape[0]} observations and {self.df.shape[1]} features")
        print(f"Target variable: {self.target_column}")
        print(f"Missing data present in {len(missing_analysis[missing_analysis['Missing Count'] > 0])} columns")
        print(f"Data quality issues identified: {len(quality_issues)}")
        
        return {
            'basic_info': basic_info,
            'missing_analysis': missing_analysis,
            'target_analysis': target_analysis,
            'categorical_analysis': categorical_analysis,
            'numerical_analysis': numerical_analysis,
            'correlation_analysis': correlation_analysis,
            'quality_issues': quality_issues
        }

if __name__ == "__main__":
    # Initialize EDA
    eda = PhysicalMedicineEDA('Talent_Academy_Case_DT_2025.xlsx')
    
    # Run complete EDA
    results = eda.run_complete_eda()
