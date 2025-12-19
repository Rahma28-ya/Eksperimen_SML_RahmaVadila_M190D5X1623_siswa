# automate_RahmaVadilla(M190D5X1623)_siswa.py

import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# 1. Load Data
def load_data(path):
    return pd.read_csv(path)

# 2. Cleaning Data
def clean_data(df):
    df = df.drop_duplicates()

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    return df

# 3. Split Features & Target
def split_features_target(df, target='Churn'):
    X = df.drop([target, 'customerID'], axis=1)
    y = df[target]
    return X, y

# 4. Preprocessing
def preprocess_features(X):
    categorical_features = X.select_dtypes(include='object').columns
    numerical_features = X.select_dtypes(include=['int64', 'float64']).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ]
    )

    X_processed = preprocessor.fit_transform(X)

    feature_names = (
        list(numerical_features) +
        list(preprocessor.named_transformers_['cat']
             .get_feature_names_out(categorical_features))
    )

    X_processed_df = pd.DataFrame(X_processed, columns=feature_names)

    return X_processed_df

# 5. Main Pipeline
def run_pipeline(input_path, output_path):
    df = load_data(input_path)
    df = clean_data(df)
    X, y = split_features_target(df)

    X_processed = preprocess_features(X)

    final_df = pd.concat([X_processed, y.reset_index(drop=True)], axis=1)
    final_df.to_csv(output_path, index=False)

    print("Preprocessing selesai.")
    print("Output disimpan di:", output_path)
    print("Shape data akhir:", final_df.shape)

# Entry Point
if __name__ == "__main__":
    INPUT_PATH = "namadataset_raw/telco_customer_churn_raw.csv"
    OUTPUT_PATH = "preprocessing/namadataset_preprocessing/telco_customer_churn_preprocessing.csv"

    run_pipeline(INPUT_PATH, OUTPUT_PATH)