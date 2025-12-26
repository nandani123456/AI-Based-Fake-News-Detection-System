import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler
import joblib
import os
import shutil
from synthetic_data_generator import SyntheticDataGenerator
from preprocessing import preprocess_corpus
import warnings
warnings.filterwarnings('ignore')

def create_high_quality_training_data():
    """Create high-quality, diverse training data with proper balance"""
    print("Creating high-quality training data...")
    
    # Initialize generator
    generator = SyntheticDataGenerator(random_seed=42)
    
    # Generate balanced data with more samples
    print("Generating real news samples...")
    real_samples = generator.generate_real_news(2000)
    print("Generating fake news samples...")
    fake_samples = generator.generate_fake_news(2000)
    
    # Create DataFrame
    data = []
    for text in real_samples:
        data.append({'text': text, 'label': 'real'})
    for text in fake_samples:
        data.append({'text': text, 'label': 'fake'})
    
    df = pd.DataFrame(data)
    
    # Shuffle data
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    
    print(f"Generated {len(df)} samples")
    print(f"Real: {len(df[df['label'] == 'real'])}")
    print(f"Fake: {len(df[df['label'] == 'fake'])}")
    
    return df

def train_high_accuracy_models():
    """Train models with advanced techniques for maximum accuracy"""
    print("Starting High-Accuracy Training Pipeline...")
    
    # Create high-quality training data
    df = create_high_quality_training_data()
    
    # Split data
    X = df['text'].values
    y = df['label'].values
    
    # Convert labels to binary (0 = fake, 1 = real)
    y_binary = (y == 'real').astype(int)
    
    print(f"Label distribution: {np.bincount(y_binary)}")
    
    # Stratified split to maintain class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )
    
    print(f"Training set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Clean text
    print("Preprocessing text...")
    Xtr_clean = preprocess_corpus(X_train)
    Xte_clean = preprocess_corpus(X_test)
    
    # Create advanced vectorizer
    print("Creating feature vectors...")
    vectorizer = TfidfVectorizer(
        max_features=25000,  # More features
        ngram_range=(1, 4),  # Up to 4-grams
        stop_words='english',
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,  # Use sublinear TF scaling
        use_idf=True
    )
    
    X_train_tfidf = vectorizer.fit_transform(Xtr_clean)
    X_test_tfidf = vectorizer.transform(Xte_clean)
    
    print(f"Feature matrix shape: {X_train_tfidf.shape}")
    
    # Train multiple high-performance models
    models = {}
    results = {}
    
    # 1. Optimized Logistic Regression
    print("Training optimized Logistic Regression...")
    lr = LogisticRegression(
        C=100.0,  # Higher C for more complex patterns
        max_iter=3000,
        solver='liblinear',  # Better for text data
        class_weight='balanced',  # Handle class imbalance
        random_state=42
    )
    lr.fit(X_train_tfidf, y_train)
    models['logistic_regression'] = lr
    y_pred = lr.predict(X_test_tfidf)
    y_pred_proba = lr.predict_proba(X_test_tfidf)[:, 1]
    results['logistic_regression'] = evaluate_model_detailed(y_test, y_pred, y_pred_proba, 'Logistic Regression')
    
    # 2. Optimized Random Forest
    print("Training optimized Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300,  # More trees
        max_depth=25,
        min_samples_split=3,
        min_samples_leaf=1,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_tfidf, y_train)
    models['random_forest'] = rf
    y_pred = rf.predict(X_test_tfidf)
    y_pred_proba = rf.predict_proba(X_test_tfidf)[:, 1]
    results['random_forest'] = evaluate_model_detailed(y_test, y_pred, y_pred_proba, 'Random Forest')
    
    # 3. Optimized SVM
    print("Training optimized SVM...")
    svm = SVC(
        C=10.0,
        kernel='rbf',
        gamma='scale',
        probability=True,
        class_weight='balanced',
        random_state=42
    )
    svm.fit(X_train_tfidf, y_train)
    models['svm'] = svm
    y_pred = svm.predict(X_test_tfidf)
    y_pred_proba = svm.predict_proba(X_test_tfidf)[:, 1]
    results['svm'] = evaluate_model_detailed(y_test, y_pred, y_pred_proba, 'SVM')
    
    # 4. Gradient Boosting
    print("Training Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,  # Lower learning rate
        max_depth=10,
        subsample=0.8,
        random_state=42
    )
    gb.fit(X_train_tfidf, y_train)
    models['gradient_boosting'] = gb
    y_pred = gb.predict(X_test_tfidf)
    y_pred_proba = gb.predict_proba(X_test_tfidf)[:, 1]
    results['gradient_boosting'] = evaluate_model_detailed(y_test, y_pred, y_pred_proba, 'Gradient Boosting')
    
    # 5. AdaBoost
    print("Training AdaBoost...")
    ada = AdaBoostClassifier(
        n_estimators=200,
        learning_rate=0.1,
        random_state=42
    )
    ada.fit(X_train_tfidf, y_train)
    models['adaboost'] = ada
    y_pred = ada.predict(X_test_tfidf)
    y_pred_proba = ada.predict_proba(X_test_tfidf)[:, 1]
    results['adaboost'] = evaluate_model_detailed(y_test, y_pred, y_pred_proba, 'AdaBoost')
    
    # 6. Advanced Voting Classifier
    print("Training advanced Voting Classifier...")
    voting_clf = VotingClassifier(
        estimators=[
            ('lr', models['logistic_regression']),
            ('rf', models['random_forest']),
            ('gb', models['gradient_boosting']),
            ('ada', models['adaboost'])
        ],
        voting='soft'
    )
    voting_clf.fit(X_train_tfidf, y_train)
    models['voting_classifier'] = voting_clf
    y_pred = voting_clf.predict(X_test_tfidf)
    y_pred_proba = voting_clf.predict_proba(X_test_tfidf)[:, 1]
    results['voting_classifier'] = evaluate_model_detailed(y_test, y_pred, y_pred_proba, 'Voting Classifier')
    
    # Print comprehensive results
    print_comprehensive_results(results)
    
    # Create advanced visualizations
    create_accuracy_visualizations(results, models, X_test, y_test, vectorizer, X_test_tfidf)
    
    # Save models and vectorizer
    save_high_accuracy_models(models, vectorizer)
    
    return results, models, vectorizer

def evaluate_model_detailed(y_true, y_pred, y_pred_proba, model_name):
    """Evaluate model with comprehensive metrics"""
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    
    # Per-class metrics
    precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1]
    )
    
    # ROC AUC
    try:
        roc_auc = roc_auc_score(y_true, y_pred_proba)
    except:
        roc_auc = 0.0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'fake_precision': precision_per_class[0],
        'fake_recall': recall_per_class[0],
        'fake_f1': f1_per_class[0],
        'real_precision': precision_per_class[1],
        'real_recall': recall_per_class[1],
        'real_f1': f1_per_class[1],
        'model_name': model_name
    }

def print_comprehensive_results(results):
    """Print detailed results with focus on accuracy"""
    print("\nCOMPREHENSIVE MODEL PERFORMANCE RESULTS:")
    print("=" * 120)
    
    # Sort by accuracy
    sorted_results = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
    
    for model_name, metrics in sorted_results:
        print(f"\n{model_name.upper()}:")
        print(f"   Overall Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']:.1%})")
        print(f"   ROC AUC Score: {metrics['roc_auc']:.4f}")
        print(f"   Overall F1-Score: {metrics['f1']:.4f}")
        print(f"   Fake News - Precision: {metrics['fake_precision']:.4f}, Recall: {metrics['fake_recall']:.4f}, F1: {metrics['fake_f1']:.4f}")
        print(f"   Real News  - Precision: {metrics['real_precision']:.4f}, Recall: {metrics['real_recall']:.4f}, F1: {metrics['real_f1']:.4f}")
        print("-" * 60)

def create_accuracy_visualizations(results, models, X_test, y_test, vectorizer, X_test_tfidf):
    """Create visualizations focused on accuracy"""
    print("Creating accuracy-focused visualizations...")
    
    if os.path.exists('plots'):
        shutil.rmtree('plots')
    os.makedirs('plots', exist_ok=True)
    
    # 1. Accuracy Comparison
    plt.figure(figsize=(15, 10))
    
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    fake_accuracies = [results[name]['fake_recall'] for name in model_names]
    roc_aucs = [results[name]['roc_auc'] for name in model_names]
    
    x = np.arange(len(model_names))
    width = 0.25
    
    plt.subplot(2, 2, 1)
    bars = plt.bar(x, accuracies, width, alpha=0.8, color='blue', label='Overall Accuracy')
    plt.xlabel('Models')
    plt.ylabel('Accuracy')
    plt.title('Model Accuracy Comparison')
    plt.xticks(x, model_names, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom')
    
    # 2. Fake News Detection Performance
    plt.subplot(2, 2, 2)
    bars = plt.bar(x, fake_accuracies, width, alpha=0.8, color='red', label='Fake News Accuracy')
    plt.xlabel('Models')
    plt.ylabel('Accuracy')
    plt.title('Fake News Detection Accuracy')
    plt.xticks(x, model_names, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom')
    
    # 3. ROC AUC Comparison
    plt.subplot(2, 2, 3)
    bars = plt.bar(x, roc_aucs, width, alpha=0.8, color='green', label='ROC AUC')
    plt.xlabel('Models')
    plt.ylabel('ROC AUC Score')
    plt.title('ROC AUC Comparison')
    plt.xticks(x, model_names, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom')
    
    # 4. Confusion Matrix for Best Model
    plt.subplot(2, 2, 4)
    best_model_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
    best_model = models[best_model_name]
    
    y_pred = best_model.predict(X_test_tfidf)
    cm = confusion_matrix(y_test, y_pred)
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
               xticklabels=['Fake', 'Real'],
               yticklabels=['Fake', 'Real'])
    plt.title(f'Confusion Matrix - {best_model_name.upper()}\nAccuracy: {results[best_model_name]["accuracy"]:.3f}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig('plots/accuracy_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("Accuracy visualizations saved!")

def save_high_accuracy_models(models, vectorizer):
    """Save the best performing models"""
    print("Saving high-accuracy models...")
    
    os.makedirs('models', exist_ok=True)
    
    # Save all models
    for name, model in models.items():
        joblib.dump(model, f'./models/{name}.pkl')
    
    # Save vectorizer
    joblib.dump(vectorizer, './models/tfidf_vectorizer.pkl')
    
    print("Models saved successfully!")

def main():
    """Main training function"""
    try:
        results, models, vectorizer = train_high_accuracy_models()
        
        print("\nHIGH-ACCURACY TRAINING COMPLETED!")
        print("Check the 'plots' folder for accuracy visualizations")
        print("Check the 'models' folder for saved models")
        
        # Find and display best model
        best_model = max(results.items(), key=lambda x: x[1]['accuracy'])
        print(f"\nBEST PERFORMING MODEL: {best_model[0].upper()}")
        print(f"   Overall Accuracy: {best_model[1]['accuracy']:.4f} ({best_model[1]['accuracy']:.1%})")
        print(f"   Fake News Accuracy: {best_model[1]['fake_recall']:.4f} ({best_model[1]['fake_recall']:.1%})")
        print(f"   ROC AUC Score: {best_model[1]['roc_auc']:.4f}")
        
        if best_model[1]['accuracy'] > 0.8:
            print("EXCELLENT! Model achieved high accuracy!")
        elif best_model[1]['accuracy'] > 0.7:
            print("GOOD! Model achieved decent accuracy!")
        else:
            print("WARNING: Model accuracy needs improvement.")
        
    except Exception as e:
        print(f"Training failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()