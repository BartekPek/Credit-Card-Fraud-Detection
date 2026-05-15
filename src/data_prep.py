import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def load_and_split_data(data_path, test_size=0.2, random_state=42):
    """Loads and splits the dataset."""
    df = pd.read_csv(data_path)
    
    # Sort values chronologically
    df = df.sort_values(by='Time')
    
    X = df.drop(['Class', 'Time'], axis=1)
    y = df['Class']
    
    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test