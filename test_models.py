#!/usr/bin/env python3
"""
Quick test script to verify model accuracy
"""
import joblib
import pandas as pd
import numpy as np
from synthetic_data_generator import SyntheticDataGenerator
from preprocessing import preprocess_corpus

def test_model_accuracy():
    """Test the trained models with fresh data"""
    print("Testing model accuracy...")
    
    # Load the best model (Logistic Regression)
    try:
        model = joblib.load('./models/logistic_regression.pkl')
        vectorizer = joblib.load('./models/tfidf_vectorizer.pkl')
        print("Successfully loaded Logistic Regression model")
    except Exception as e:
        print(f"Failed to load models: {e}")
        return
    
    # Generate test data
    generator = SyntheticDataGenerator(random_seed=123)  # Different seed for testing
    real_samples = generator.generate_real_news(50)
    fake_samples = generator.generate_fake_news(50)
    
    # Create test data
    test_texts = real_samples + fake_samples
    test_labels = ['Real'] * 50 + ['Fake'] * 50
    
    # Preprocess
    clean_texts = preprocess_corpus(test_texts)
    X_test = vectorizer.transform(clean_texts)
    
    # Predict
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]  # Probability of being 'real'
    
    # Convert predictions to labels
    pred_labels = ['Real' if pred == 1 else 'Fake' for pred in predictions]
    
    # Calculate accuracy
    correct = sum(1 for true, pred in zip(test_labels, pred_labels) if true == pred)
    accuracy = correct / len(test_labels)
    
    # Calculate fake news accuracy
    fake_test = test_labels[50:]  # Last 50 are fake
    fake_pred = pred_labels[50:]
    fake_correct = sum(1 for true, pred in zip(fake_test, fake_pred) if true == pred)
    fake_accuracy = fake_correct / len(fake_test)
    
    # Calculate real news accuracy
    real_test = test_labels[:50]  # First 50 are real
    real_pred = pred_labels[:50]
    real_correct = sum(1 for true, pred in zip(real_test, real_pred) if true == pred)
    real_accuracy = real_correct / len(real_test)
    
    print(f"\nMODEL ACCURACY TEST RESULTS:")
    print(f"   Overall Accuracy: {accuracy:.1%} ({correct}/{len(test_labels)})")
    print(f"   Real News Accuracy: {real_accuracy:.1%} ({real_correct}/50)")
    print(f"   Fake News Accuracy: {fake_accuracy:.1%} ({fake_correct}/50)")
    
    # Show some examples
    print(f"\nSAMPLE PREDICTIONS:")
    for i in range(5):
        prob = probabilities[i] * 100
        print(f"   {i+1}. True: {test_labels[i]}, Predicted: {pred_labels[i]}, Confidence: {prob:.1f}%")
    
    if accuracy > 0.9:
        print(f"\nEXCELLENT! Model accuracy is >90%")
    elif accuracy > 0.8:
        print(f"\nGOOD! Model accuracy is >80%")
    else:
        print(f"\nWARNING! Model accuracy is low: {accuracy:.1%}")

if __name__ == "__main__":
    test_model_accuracy()
