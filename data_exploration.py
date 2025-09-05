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

def load_and_examine_data():
    """Load the dataset and perform initial examination"""
    print("="*60)
    print("LOADING AND INITIAL DATA EXAMINATION")
    print("="*60)
    
    # Load the dataset
    df = pd.read_excel('Talent_Academy_Case_DT_2025.xlsx')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Number of observations: {df.shape[0]}")
    print(f"Number of features: {df.shape[1]}")
    
    print("\nColumn names and types:")
    print(df.dtypes)
    
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nBasic statistics:")
    print(df.describe(include='all'))
    
    print("\nMissing values:")
    missing_data = df.isnull().sum()
    missing_percent = (missing_data / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing_data,
        'Missing Percentage': missing_percent
    })
    print(missing_df[missing_df['Missing Count'] > 0])
    
    return df

if __name__ == "__main__":
    df = load_and_examine_data()
