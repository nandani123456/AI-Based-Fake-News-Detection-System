import os
import subprocess
import sys

def run_basic_training():
    """Run basic training as fallback"""
    try:
        from preprocessing import preprocess_corpus, build_tfidf
        from data_loading import load_liar_split, train_test_split_df
        from models import train_logreg, train_nb, eval_classifier
        from transformer_train import fine_tune_transformer
        
        # Load data
        df = load_liar_split('train')
        
        # Ensure at least 5 samples in test; otherwise increase test_size proportionally.
        from math import ceil
        test_size = max(0.2, 5 / max(len(df), 1))
        X_train, X_test, y_train, y_test = train_test_split_df(df, test_size=test_size)
        
        # Preprocess + TF-IDF
        Xtr_clean = preprocess_corpus(X_train)
        Xte_clean = preprocess_corpus(X_test)
        tfidf, Xtr_tfidf, Xte_tfidf = build_tfidf(Xtr_clean, Xte_clean)
        
        # Baselines
        from sklearn.metrics import accuracy_score, classification_report
        logreg = train_logreg(Xtr_tfidf, y_train)
        nb = train_nb(Xtr_tfidf, y_train)
        
        logreg_metrics = eval_classifier(logreg, Xte_tfidf, y_test)
        nb_metrics = eval_classifier(nb, Xte_tfidf, y_test)
        
        print("LogReg Accuracy/F1:", round(logreg_metrics['accuracy'], 4), round(logreg_metrics['f1'], 4))
        print(logreg_metrics['report'])
        print("NaiveBayes Accuracy/F1:", round(nb_metrics['accuracy'], 4), round(nb_metrics['f1'], 4))
        print(nb_metrics['report'])
        
        # Transformer fine-tune (optional)
        if os.environ.get('RUN_TRANSFORMER', '0') == '1':
            try:
                tokenizer, tmodel, trainer, t_eval = fine_tune_transformer(
                    X_train, y_train, X_test, y_test,
                    model_name='distilbert-base-uncased', epochs=1
                )
                print("Transformer eval:", t_eval)
            except Exception as e:
                print("Transformer training skipped:", e)
        else:
            print("Transformer training skipped (set RUN_TRANSFORMER=1 to enable).")
            
        return True
        
    except Exception as e:
        print(f"Basic training failed: {e}")
        return False

def main():
    print("🚀 Starting Enhanced Training Pipeline...")
    
    # Set environment variable for transformer training
    os.environ['RUN_TRANSFORMER'] = '1'
    
    try:
        # Run the enhanced training
        from enhanced_training import main as train_main
        train_main()
        
        print("\n✅ Training completed successfully!")
        print("📊 Check the 'plots' folder for visualizations")
        print("💾 Check the 'models' folder for saved models")
        
    except Exception as e:
        print(f"❌ Enhanced training failed: {e}")
        print("🔄 Falling back to basic training...")
        
        # Fallback to basic training
        success = run_basic_training()
        
        if not success:
            print("❌ All training methods failed. Please check your dependencies.")
            print("Try running: pip install -r requirements.txt")
            return
        
    print("\n🎯 To run the interactive app:")
    print("streamlit run interactive_app.py")

if __name__ == "__main__":
    main()
