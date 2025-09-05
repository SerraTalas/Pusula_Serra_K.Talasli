import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class PhysicalMedicinePreprocessor:
    """Comprehensive data preprocessing pipeline for Physical Medicine & Rehabilitation dataset"""
    
    def __init__(self, file_path):
        self.df = pd.read_excel(file_path)
        self.target_column = 'TedaviSuresi'
        self.processed_df = None
        self.preprocessing_pipeline = None
        
    def clean_target_variable(self):
        """Clean and convert target variable to numeric format"""
        print("Cleaning target variable (TedaviSuresi)...")
        
        # Extract numeric values from treatment duration
        self.df['TedaviSuresi_numeric'] = self.df[self.target_column].str.extract('(\d+)').astype(float)
        
        # Handle any remaining non-numeric values
        self.df['TedaviSuresi_numeric'] = pd.to_numeric(self.df['TedaviSuresi_numeric'], errors='coerce')
        
        print(f"Target variable converted to numeric. Range: {self.df['TedaviSuresi_numeric'].min()} - {self.df['TedaviSuresi_numeric'].max()}")
        
        return self.df
    
    def handle_duplicates(self):
        """Remove duplicate rows"""
        print("Handling duplicate rows...")
        
        initial_count = len(self.df)
        self.df = self.df.drop_duplicates()
        final_count = len(self.df)
        
        print(f"Removed {initial_count - final_count} duplicate rows. Remaining: {final_count}")
        
        return self.df
    
    def handle_outliers(self):
        """Handle outliers in numerical columns"""
        print("Handling outliers...")
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            if col == 'HastaNo':  # Skip patient ID
                continue
                
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Cap outliers instead of removing them
            self.df[col] = np.where(self.df[col] < lower_bound, lower_bound, self.df[col])
            self.df[col] = np.where(self.df[col] > upper_bound, upper_bound, self.df[col])
            
            outliers_capped = ((self.df[col] < lower_bound) | (self.df[col] > upper_bound)).sum()
            print(f"Capped outliers in {col}: {outliers_capped}")
        
        return self.df
    
    def clean_categorical_data(self):
        """Clean and standardize categorical data"""
        print("Cleaning categorical data...")
        
        # Clean blood group data
        if 'KanGrubu' in self.df.columns:
            self.df['KanGrubu'] = self.df['KanGrubu'].str.strip()
            # Standardize blood group format
            self.df['KanGrubu'] = self.df['KanGrubu'].str.replace('0', 'O')
        
        # Clean allergy data
        if 'Alerji' in self.df.columns:
            self.df['Alerji'] = self.df['Alerji'].str.strip()
            # Standardize common allergy names
            self.df['Alerji'] = self.df['Alerji'].str.replace('POLEN', 'Polen')
            self.df['Alerji'] = self.df['Alerji'].str.replace('TOZ', 'Toz')
            self.df['Alerji'] = self.df['Alerji'].str.replace('SUCUK', 'Sucuk')
        
        # Clean gender data
        if 'Cinsiyet' in self.df.columns:
            self.df['Cinsiyet'] = self.df['Cinsiyet'].str.strip()
        
        # Clean nationality data
        if 'Uyruk' in self.df.columns:
            self.df['Uyruk'] = self.df['Uyruk'].str.strip()
        
        print("Categorical data cleaned and standardized")
        
        return self.df
    
    def create_preprocessing_pipeline(self):
        """Create a comprehensive preprocessing pipeline"""
        print("Creating preprocessing pipeline...")
        
        # Define column types
        numerical_features = ['Yas', 'UygulamaSuresi_numeric']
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
        
        # For high cardinality features, we'll handle them separately
        # as LabelEncoder doesn't work well in pipelines
        
        # Create column transformer
        self.preprocessing_pipeline = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ],
            remainder='passthrough'
        )
        
        print("Preprocessing pipeline created successfully")
        
        return self.preprocessing_pipeline
    
    def apply_preprocessing(self):
        """Apply preprocessing to the dataset"""
        print("Applying preprocessing...")
        
        # Prepare features (exclude target and patient ID)
        feature_columns = [col for col in self.df.columns 
                          if col not in [self.target_column, 'TedaviSuresi_numeric', 'HastaNo']]
        
        X = self.df[feature_columns].copy()
        y = self.df['TedaviSuresi_numeric'].copy()
        
        # Handle missing values in target
        y = y.fillna(y.median())
        
        # Also clean UygulamaSuresi if it's in features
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
        
        # Create processed dataframe
        feature_names = []
        
        # Add numerical feature names
        feature_names.extend(['Yas_scaled', 'UygulamaSuresi_numeric_scaled'])
        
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
        
        # Debug: Print shapes
        print(f"X_processed shape: {X_processed.shape}")
        print(f"X_high_card shape: {X_high_card.shape}")
        print(f"Expected feature names count: {len(feature_names)}")
        
        # Combine processed features
        X_combined = np.column_stack([X_processed, X_high_card.values])
        
        print(f"X_combined shape: {X_combined.shape}")
        
        # Adjust feature names to match actual number of features
        if len(feature_names) != X_combined.shape[1]:
            print(f"Adjusting feature names from {len(feature_names)} to {X_combined.shape[1]}")
            # Generate generic feature names for the mismatch
            while len(feature_names) < X_combined.shape[1]:
                feature_names.append(f"feature_{len(feature_names)}")
            # Or truncate if too many
            feature_names = feature_names[:X_combined.shape[1]]
        
        # Create processed dataframe
        self.processed_df = pd.DataFrame(X_combined, columns=feature_names)
        self.processed_df['target'] = y.values
        
        print(f"Preprocessing completed. Final shape: {self.processed_df.shape}")
        
        return self.processed_df
    
    def get_feature_importance_analysis(self):
        """Analyze feature importance and correlations"""
        print("Analyzing feature importance...")
        
        if self.processed_df is None:
            print("Please run preprocessing first")
            return None
        
        # Calculate correlation with target
        correlations = self.processed_df.corr()['target'].abs().sort_values(ascending=False)
        
        print("Top 10 features correlated with target:")
        print(correlations.head(10))
        
        return correlations
    
    def save_processed_data(self, filename='processed_data.csv'):
        """Save processed data to CSV"""
        if self.processed_df is not None:
            self.processed_df.to_csv(filename, index=False)
            print(f"Processed data saved to {filename}")
        else:
            print("No processed data to save")
    
    def run_complete_preprocessing(self):
        """Run complete preprocessing pipeline"""
        print("STARTING COMPLETE DATA PREPROCESSING")
        print("="*60)
        
        # Step 1: Clean target variable
        self.clean_target_variable()
        
        # Step 2: Handle duplicates
        self.handle_duplicates()
        
        # Step 3: Handle outliers
        self.handle_outliers()
        
        # Step 4: Clean categorical data
        self.clean_categorical_data()
        
        # Step 5: Create preprocessing pipeline
        self.create_preprocessing_pipeline()
        
        # Step 6: Apply preprocessing
        processed_data = self.apply_preprocessing()
        
        # Step 7: Analyze feature importance
        feature_importance = self.get_feature_importance_analysis()
        
        # Step 8: Save processed data
        self.save_processed_data()
        
        print("\n" + "="*60)
        print("PREPROCESSING SUMMARY")
        print("="*60)
        print(f"Original dataset shape: {self.df.shape}")
        print(f"Processed dataset shape: {processed_data.shape}")
        print(f"Target variable: {self.target_column}")
        print("Missing values handled: Yes")
        print("Outliers handled: Yes")
        print("Categorical variables encoded: Yes")
        print("Numerical variables scaled: Yes")
        
        return processed_data, feature_importance

if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = PhysicalMedicinePreprocessor('Talent_Academy_Case_DT_2025.xlsx')
    
    # Run complete preprocessing
    processed_data, feature_importance = preprocessor.run_complete_preprocessing()
