"""
AIC380 Lab Assignment 3 - Data Pipeline Module
Water Quality Classification Project

Purpose: Leakage-free data preprocessing, cleaning, and splitting pipeline
Roman Urdu mein har step ka explanation comments mein diya gaya hai
"""

import pandas as pd
import numpy as np
import yaml
import json
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight

# Set random seed for reproducibility
np.random.seed(42)


def load_config(config_path: str = 'configs/config.yaml') -> dict:
    """
    Load configuration from YAML file

    Roman Urdu: Config file se settings load karte hain
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def load_raw_data(config: dict) -> pd.DataFrame:
    """
    Load raw dataset from CSV

    Roman Urdu: CSV file ko pandas DataFrame mein load karte hain
    """
    raw_path = config['data']['raw_path']
    print(f"\n[DATA] Loading data from: {raw_path}")

    df = pd.read_csv(raw_path)
    print(f"[OK] Loaded {len(df)} rows and {len(df.columns)} columns")

    return df


def clean_data(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Clean dataset: remove duplicates and handle invalid values

    Roman Urdu:
    1. Duplicates hatate hain (same row agar do baar hai to ek rakhte hain)
    2. Invalid values handle karte hain:
       - Negative Fluoride (F < 0): physically impossible
       - Extreme pH: 0 se 14 ke bahar physically impossible
       - Extreme TDS: negative ya bohot zyada (> 50000)
    """
    print("\n[CLEAN] Data Cleaning Started...")
    initial_rows = len(df)

    # Step 1: Remove duplicates
    # Roman Urdu: Duplicates hatao - agar same row do baar hai to sirf ek rakho
    df = df.drop_duplicates()
    duplicates_removed = initial_rows - len(df)
    print(f"     >> Duplicates removed: {duplicates_removed}")

    # Step 2: Handle invalid pH values
    # Roman Urdu: pH 0 se 14 ke beech hona chahiye (chemistry ka rule)
    if 'pH' in df.columns:
        invalid_pH = df[(df['pH'] < config['cleaning']['pH_min']) |
                       (df['pH'] > config['cleaning']['pH_max'])]
        df = df[(df['pH'] >= config['cleaning']['pH_min']) &
               (df['pH'] <= config['cleaning']['pH_max'])]
        print(f"     >> Invalid pH rows removed: {len(invalid_pH)}")

    # Step 3: Handle negative or extreme TDS values
    # Roman Urdu: TDS negative nahi ho sakta aur 50000 se zyada abnormal hai
    if 'TDS' in df.columns:
        invalid_TDS = df[(df['TDS'] < config['cleaning']['TDS_min']) |
                        (df['TDS'] > config['cleaning']['TDS_max'])]
        df = df[(df['TDS'] >= config['cleaning']['TDS_min']) &
               (df['TDS'] <= config['cleaning']['TDS_max'])]
        print(f"     >> Invalid TDS rows removed: {len(invalid_TDS)}")

    # Step 4: Handle negative Fluoride values
    # Roman Urdu: Fluoride concentration negative nahi ho sakta
    if 'F' in df.columns:
        invalid_F = df[df['F'] < config['cleaning']['F_min']]
        df = df[df['F'] >= config['cleaning']['F_min']]
        print(f"     >> Negative Fluoride rows removed: {len(invalid_F)}")

    # Step 5: Remove rows with missing values in features or target
    # Roman Urdu: Agar kisi row mein features ya target missing hai to use hatao
    features = config['data']['features']
    target = config['data']['target']

    rows_before = len(df)
    df = df.dropna(subset=features + [target])
    missing_removed = rows_before - len(df)
    print(f"     >> Rows with missing values removed: {missing_removed}")

    final_rows = len(df)
    total_removed = initial_rows - final_rows
    print(f"[OK] Cleaning Complete: {total_removed} rows removed, {final_rows} rows remaining")

    return df


def select_features(df: pd.DataFrame, config: dict) -> tuple:
    """
    Select 14 chemical features and target variable
    Exclude WQI and location columns

    Roman Urdu:
    - Sirf 14 chemical parameters select karte hain (input features)
    - WQI aur location columns (State, District, etc.) exclude karte hain
    - Target variable alag rakhte hain
    """
    print("\n[FEATURE] Feature Selection...")

    features = config['data']['features']
    target = config['data']['target']

    # Check if all features exist
    # Roman Urdu: Check karo ke saare features dataset mein hain ya nahi
    missing_features = [f for f in features if f not in df.columns]
    if missing_features:
        raise ValueError(f"Missing features in dataset: {missing_features}")

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in dataset")

    X = df[features].copy()
    y = df[target].copy()

    print(f"     >> Selected {len(features)} features")
    print(f"     >> Target: {target}")
    print(f"     >> Total samples: {len(X)}")

    return X, y


def stratified_split(X: pd.DataFrame, y: pd.Series, config: dict) -> tuple:
    """
    Perform stratified train/val/test split

    Roman Urdu:
    1. Data ko 70% train, 15% val, 15% test mein divide karte hain
    2. Stratified split - har split mein har class ka proportion equal rakho
    3. Seed = 42 (reproducibility ke liye - har baar same split milega)

    Viva: Stratified split kyun?
    Answer: Class imbalance hai. Stratification se har split mein har class ka
            percentage equal rahega. Agar randomly split karein to kisi split mein
            koi class completely missing ho sakti hai.
    """
    print("\n[SPLIT] Stratified Split (70/15/15)...")

    seed = config['seed']
    train_ratio = config['split']['train_ratio']
    val_ratio = config['split']['val_ratio']
    test_ratio = config['split']['test_ratio']

    # Verify ratios sum to 1.0
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Split ratios must sum to 1.0"

    # First split: 70% train, 30% temp
    # Roman Urdu: Pehle 70% train alag karo, baaki 30% temp mein rakho
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y,
        test_size=(1 - train_ratio),  # 0.30 (30%)
        stratify=y,
        random_state=seed
    )

    # Second split: 50-50 from temp = 15% val, 15% test
    # Roman Urdu: Ab 30% temp ko half-half kar do = 15% val aur 15% test
    relative_val_ratio = val_ratio / (val_ratio + test_ratio)  # 0.5

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=(1 - relative_val_ratio),  # 0.5 (50% of temp)
        stratify=y_temp,
        random_state=seed
    )

    # Print split statistics
    print(f"     >> Train set: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
    print(f"     >> Val set:   {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
    print(f"     >> Test set:  {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")

    # Verify class distribution (stratification check)
    print("\n   [VERIFY] Class Distribution Verification:")
    print("   " + "-" * 60)
    for class_name in y.unique():
        train_pct = (y_train == class_name).sum() / len(y_train) * 100
        val_pct = (y_val == class_name).sum() / len(y_val) * 100
        test_pct = (y_test == class_name).sum() / len(y_test) * 100
        print(f"   {class_name:30s} | Train: {train_pct:5.1f}% | Val: {val_pct:5.1f}% | Test: {test_pct:5.1f}%")

    # Save split indices for Lab 4 reproducibility
    # Roman Urdu: Split indices save karo taake Lab 4 mein exact same test set use kar sakein
    split_indices = {
        'train_indices': X_train.index.tolist(),
        'val_indices': X_val.index.tolist(),
        'test_indices': X_test.index.tolist()
    }

    return X_train, X_val, X_test, y_train, y_val, y_test, split_indices


def encode_labels(y_train: pd.Series, y_val: pd.Series, y_test: pd.Series,
                  config: dict) -> tuple:
    """
    Encode target labels (string -> integers)

    Roman Urdu:
    - Target labels ko numbers mein convert karte hain
    - E.g., "Good" -> 0, "Excellent" -> 1, etc.
    - IMPORTANT: LabelEncoder sirf training data par fit karte hain (leakage prevent)

    Viva: Encoder sirf train par fit kyun?
    Answer: Data leakage rokne ke liye. Agar test data ke labels bhi fit mein use karein
            to model ko unfair advantage milega. Train par fit karo, baaki sab par transform.
    """
    print("\n[ENCODE] Label Encoding...")

    # Fit encoder on training data only
    # Roman Urdu: LabelEncoder sirf training labels par fit karo
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)

    # Transform val and test using same encoder
    # Roman Urdu: Same encoder se val aur test ko transform karo
    y_val_encoded = label_encoder.transform(y_val)
    y_test_encoded = label_encoder.transform(y_test)

    # Create class mapping (number -> label)
    class_map = {int(i): label for i, label in enumerate(label_encoder.classes_)}

    print(f"     >> Number of classes: {len(class_map)}")
    print(f"     >> Class mapping:")
    for idx, label in class_map.items():
        print(f"      {idx} -> {label}")

    return y_train_encoded, y_val_encoded, y_test_encoded, label_encoder, class_map


def compute_class_weights_sklearn(y_train_encoded: np.ndarray) -> dict:
    """
    Compute class weights for imbalanced dataset

    Roman Urdu:
    - Imbalanced dataset ke liye class weights calculate karte hain
    - Jis class ke kam samples hain, uski weight zyada hogi
    - Ye weights CrossEntropyLoss mein use honge

    Formula: weight[c] = n_samples / (n_classes × n_samples_class[c])

    Viva: Class weights kyun?
    Answer: Agar kisi class ke bohot kam samples hain to model use ignore kar sakta hai
            (kyunki mostly other classes ke examples dekhega). Class weights se minority
            class ki errors ko zyada penalty milti hai, so model use bhi seekhne par
            forced hota hai.
    """
    print("\n[WEIGHTS] Computing Class Weights (for imbalanced dataset)...")

    classes = np.unique(y_train_encoded)
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_train_encoded
    )

    # Create dictionary mapping
    class_weights_dict = {int(c): float(w) for c, w in zip(classes, class_weights)}

    print(f"     >> Class weights computed:")
    for class_idx, weight in class_weights_dict.items():
        count = (y_train_encoded == class_idx).sum()
        print(f"      Class {class_idx}: weight={weight:.4f} (samples={count})")

    return class_weights_dict


def scale_features(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame) -> tuple:
    """
    Scale features using StandardScaler (LEAKAGE-FREE)

    Roman Urdu:
    - StandardScaler se features ko normalize karte hain (mean=0, std=1)
    - IMPORTANT: Scaler sirf training data par fit karte hain
    - Val aur test ko train ke statistics se transform karte hain

    Formula: scaled_value = (value - mean) / std

    Viva: Scaler sirf train par fit kyun?
    Answer: DATA LEAKAGE rokne ke liye! Agar test data ki mean/std training mein use karein
            to model ko test data ke baare mein information mil jayegi. Ye cheating hai.
            Real-world mein bhi naye data ka mean/std pata nahi hota - sirf training data
            ke statistics use kar sakte hain.
    """
    print("\n[SCALE] Feature Scaling (StandardScaler)...")

    # Fit scaler on training data ONLY
    # Roman Urdu: Scaler ko SIRF training data par fit karo
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform val and test using training statistics
    # Roman Urdu: Val aur test ko training ke mean/std se transform karo
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    print(f"     >> Scaling applied using training data statistics")
    print(f"     >> Feature means (from training): {scaler.mean_[:5]}... (showing first 5)")
    print(f"     >> Feature stds (from training):  {scaler.scale_[:5]}... (showing first 5)")

    # Convert back to DataFrame with column names
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
    X_val_scaled = pd.DataFrame(X_val_scaled, columns=X_val.columns, index=X_val.index)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def save_preprocessors(scaler, label_encoder, class_map, class_weights_dict,
                       split_indices, config: dict):
    """
    Save all preprocessing artifacts for Lab 4 reuse

    Roman Urdu:
    - Saare preprocessing objects save karte hain
    - Lab 4 aur Lab Terminal mein ye same objects load karke use karenge
    - Is se guarantee hai ke same preprocessing har jagah use ho rahi hai
    """
    print("\n[SAVE] Saving Preprocessing Artifacts...")

    preprocessors_path = Path(config['paths']['preprocessors'])
    preprocessors_path.mkdir(parents=True, exist_ok=True)

    # Save scaler
    scaler_path = preprocessors_path / 'scaler.pkl'
    joblib.dump(scaler, scaler_path)
    print(f"     >> Saved: {scaler_path}")

    # Save class map
    class_map_path = preprocessors_path / 'class_map.json'
    with open(class_map_path, 'w') as f:
        json.dump(class_map, f, indent=2)
    print(f"     >> Saved: {class_map_path}")

    # Save class weights
    class_weights_path = preprocessors_path / 'class_weights.json'
    with open(class_weights_path, 'w') as f:
        json.dump(class_weights_dict, f, indent=2)
    print(f"     >> Saved: {class_weights_path}")

    # Save split indices
    split_indices_path = preprocessors_path / 'split_indices.json'
    with open(split_indices_path, 'w') as f:
        json.dump(split_indices, f, indent=2)
    print(f"     >> Saved: {split_indices_path}")

    print(f"[OK] All preprocessing artifacts saved to {preprocessors_path}")


def save_processed_splits(X_train, X_val, X_test, y_train, y_val, y_test, config: dict):
    """
    Save processed train/val/test splits to CSV

    Roman Urdu:
    - Processed data ko CSV files mein save karte hain
    - Baad mein training ke liye directly load kar sakte hain
    """
    print("\n[SAVE] Saving Processed Splits...")

    processed_path = Path(config['data']['processed_path'])
    processed_path.mkdir(parents=True, exist_ok=True)

    # Combine features and target
    train_df = X_train.copy()
    train_df[config['data']['target']] = y_train

    val_df = X_val.copy()
    val_df[config['data']['target']] = y_val

    test_df = X_test.copy()
    test_df[config['data']['target']] = y_test

    # Save to CSV
    train_path = processed_path / 'train.csv'
    val_path = processed_path / 'val.csv'
    test_path = processed_path / 'test.csv'

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"     >> Saved: {train_path} ({len(train_df)} samples)")
    print(f"     >> Saved: {val_path} ({len(val_df)} samples)")
    print(f"     >> Saved: {test_path} ({len(test_df)} samples)")


def main():
    """
    Main data pipeline execution

    Roman Urdu:
    Ye main function hai jo saare steps ko order mein execute karta hai:
    1. Config load karo
    2. Raw data load karo
    3. Data clean karo (duplicates, invalid values)
    4. Features aur target select karo
    5. Stratified split karo (70/15/15)
    6. Labels encode karo (string -> numbers)
    7. Class weights compute karo (imbalance ke liye)
    8. Features scale karo (normalization)
    9. Sab kuch save karo (preprocessors aur processed data)
    """
    print("=" * 70)
    print("AIC380 Lab 3 - Data Pipeline Started")
    print("=" * 70)

    # Step 1: Load config
    config = load_config()

    # Step 2: Load raw data
    df = load_raw_data(config)

    # Step 3: Clean data
    df_clean = clean_data(df, config)

    # Step 4: Select features
    X, y = select_features(df_clean, config)

    # Step 5: Stratified split
    X_train, X_val, X_test, y_train, y_val, y_test, split_indices = stratified_split(
        X, y, config
    )

    # Step 6: Encode labels
    y_train_encoded, y_val_encoded, y_test_encoded, label_encoder, class_map = encode_labels(
        y_train, y_val, y_test, config
    )

    # Step 7: Compute class weights
    class_weights_dict = compute_class_weights_sklearn(y_train_encoded)

    # Step 8: Scale features
    X_train_scaled, X_val_scaled, X_test_scaled, scaler = scale_features(
        X_train, X_val, X_test
    )

    # Step 9: Save preprocessors
    save_preprocessors(
        scaler, label_encoder, class_map, class_weights_dict,
        split_indices, config
    )

    # Step 10: Save processed splits
    save_processed_splits(
        X_train_scaled, X_val_scaled, X_test_scaled,
        y_train_encoded, y_val_encoded, y_test_encoded,
        config
    )

    print("\n" + "=" * 70)
    print("[SUCCESS] Data Pipeline Completed Successfully!")
    print("=" * 70)
    print("\n[SUMMARY]:")
    print(f"   • Original data: {len(df)} samples")
    print(f"   • After cleaning: {len(df_clean)} samples")
    print(f"   • Train set: {len(X_train_scaled)} samples")
    print(f"   • Val set: {len(X_val_scaled)} samples")
    print(f"   • Test set: {len(X_test_scaled)} samples")
    print(f"   • Number of features: {X_train_scaled.shape[1]}")
    print(f"   • Number of classes: {len(class_map)}")
    print("\n[OUTPUTS]:")
    print(f"   • Preprocessors: saved_models/preprocessors/")
    print(f"   • Processed data: data/processed/")
    print("\n[NEXT STEPS]:")
    print("   1. Implement baseline models (src/baselines/)")
    print("   2. Train models using processed data")
    print("   3. Evaluate and compare performance")


if __name__ == "__main__":
    main()
