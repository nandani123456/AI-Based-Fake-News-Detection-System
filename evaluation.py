import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from rouge_score import rouge_scorer

def evaluate_classification(y_true, y_pred, target_names=('Fake','Real')):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=target_names)
    return {'accuracy': acc, 'precision': p, 'recall': r, 'f1': f1, 'confusion_matrix': cm, 'report': report}

def rouge_scores(references, summaries):
    scorer = rouge_scorer.RougeScorer(['rouge1','rouge2','rougeL'], use_stemmer=True)
    scores = [scorer.score(ref, summ) for ref, summ in zip(references, summaries)]
    avg = {}
    for k in ['rouge1','rouge2','rougeL']:
        avg[k] = float(np.mean([s[k].fmeasure for s in scores]))
    return avg


