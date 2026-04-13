"""
IPL Match Winner Prediction - Advanced Model Training
Trains Logistic Regression model with comprehensive evaluation
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_and_preprocess_data():
    """
    Load the IPL dataset and perform advanced preprocessing
    """
    print("🏏 Loading IPL dataset...")
    print("="*50)
    
    # Load dataset
    df = pd.read_csv('ipl_matches.csv')
    print(f"✅ Dataset loaded: {df.shape[0]} matches, {df.shape[1]} features")
    
    # Display basic info
    print(f"\n📊 Dataset Overview:")
    print(f"   - Teams: {df['team1'].nunique()}")
    print(f"   - Venues: {df['venue'].nunique()}")
    print(f"   - Seasons: {df['season'].nunique() if 'season' in df.columns else 1}")
    
    # Create feature matrix X and target variable y
    # Features: team1, team2, toss_winner, venue
    X = df[['team1', 'team2', 'toss_winner', 'venue']]
    y = df['winner']
    
    # Encode categorical variables
    print(f"\n🔄 Encoding categorical variables...")
    
    # Initialize label encoders for each feature
    encoders = {}
    
    # Encode each categorical column
    for column in X.columns:
        le = LabelEncoder()
        X[column] = le.fit_transform(X[column])
        encoders[column] = le
        print(f"   ✓ Encoded {column}: {len(le.classes_)} unique values")
    
    # Encode target variable
    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y)
    print(f"   ✓ Encoded winner: {len(target_encoder.classes_)} unique classes")
    
    # Save encoders for later use
    with open('encoders.pkl', 'wb') as f:
        pickle.dump(encoders, f)
    
    with open('target_encoder.pkl', 'wb') as f:
        pickle.dump(target_encoder, f)
    
    print(f"\n💾 Encoders saved successfully!")
    
    return X, y_encoded, target_encoder, df

def train_model(X, y):
    """
    Train Logistic Regression model with cross-validation
    """
    print("\n" + "="*50)
    print("🎯 Training Logistic Regression Model")
    print("="*50)
    
    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Data Split:")
    print(f"   - Training set: {X_train.shape[0]} matches ({X_train.shape[0]/X.shape[0]*100:.1f}%)")
    print(f"   - Testing set: {X_test.shape[0]} matches ({X_test.shape[0]/X.shape[0]*100:.1f}%)")
    
    # Create and train Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    
    print(f"\n🔄 Training model with cross-validation...")
    model.fit(X_train, y_train)
    
    # Cross-validation scores
    cv_scores = cross_val_score(model, X, y, cv=5)
    print(f"\n📈 Cross-Validation Scores:")
    print(f"   - Mean CV Score: {cv_scores.mean():.3f}")
    print(f"   - Std CV Score: {cv_scores.std():.3f}")
    print(f"   - Individual Scores: {cv_scores}")
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n✅ Model Performance:")
    print(f"   - Test Accuracy: {accuracy * 100:.2f}%")
    
    return model, X_test, y_test, y_pred

def plot_confusion_matrix(y_test, y_pred, target_encoder):
    """
    Create and display confusion matrix visualization
    """
    cm = confusion_matrix(y_test, y_pred)
    
    # Create figure
    plt.figure(figsize=(12, 10))
    
    # Plot confusion matrix
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_encoder.classes_,
                yticklabels=target_encoder.classes_)
    plt.title('Confusion Matrix - IPL Winner Prediction', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Winner', fontsize=12)
    plt.ylabel('Actual Winner', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('confusion_matrix.png', dpi=100, bbox_inches='tight')
    print(f"\n📊 Confusion matrix saved as 'confusion_matrix.png'")
    
    return plt

    # Get feature names
    feature_names = list(encoders.keys())
    
    # Get coefficients (average absolute value for multi-class)
    if hasattr(model, 'coef_'):
        coef_means = np.abs(model.coef_).mean(axis=0)
        
        # Create bar plot
        plt.figure(figsize=(10, 6))
        bars = plt.barh(feature_names, coef_means, color='coral')
        plt.xlabel('Average Coefficient Magnitude', fontsize=12)
        plt.title('Feature Importance in Prediction', fontsize=14, fontweight='bold')
        
        # Add value labels
        for bar in bars:
            width = bar.get_width()
            plt.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=100, bbox_inches='tight')
        print(f"📊 Feature importance plot saved as 'feature_importance.png'")

def save_model(model):
    """
    Save the trained model to a pickle file
    """
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print(f"\n💾 Model saved successfully as 'model.pkl'")

def print_detailed_report(y_test, y_pred, target_encoder):
    """
    Print detailed classification report
    """
    print(f"\n📋 Detailed Classification Report:")
    print("="*50)
    
    # Calculate per-class accuracy
    report = classification_report(y_test, y_pred, 
                                  target_names=target_encoder.classes_,
                                  output_dict=True)
    
    # Create summary dataframe
    summary_data = []
    for team in target_encoder.classes_:
        if team in report:
            summary_data.append({
                'Team': team,
                'Precision': f"{report[team]['precision']:.3f}",
                'Recall': f"{report[team]['recall']:.3f}",
                'F1-Score': f"{report[team]['f1-score']:.3f}"
            })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    
    # Overall accuracy
    print(f"\n🎯 Overall Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")

if __name__ == "__main__":
    print("🏏 IPL Match Winner Prediction - Advanced Model Training")
    print("="*50)
    
    # Step 1: Load and preprocess data
    X, y_encoded, target_encoder, df = load_and_preprocess_data()
    
    # Step 2: Train model
    model, X_test, y_test, y_pred = train_model(X, y_encoded)
    
    # Step 3: Generate visualizations
    print(f"\n📊 Generating Visualizations...")
    plot_confusion_matrix(y_test, y_pred, target_encoder)
    # plot_feature_importance(model, encoders)
    
    # Step 4: Print detailed report
    print_detailed_report(y_test, y_pred, target_encoder)
    
    # Step 5: Save model
    save_model(model)
    
    print("\n" + "="*50)
    print("✅ Training completed successfully!")
    print("📁 Generated files:")
    print("   - model.pkl (trained model)")
    print("   - encoders.pkl (feature encoders)")
    print("   - target_encoder.pkl (target encoder)")
    print("   - confusion_matrix.png (confusion matrix visualization)")
    print("   - feature_importance.png (feature importance plot)")
    print("="*50)