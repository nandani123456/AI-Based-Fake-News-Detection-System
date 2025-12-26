import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

def train_logreg(Xtr, ytr, C=2.0, max_iter=500):
    clf = LogisticRegression(max_iter=max_iter, C=C, solver='lbfgs')
    clf.fit(Xtr, ytr)
    return clf

def train_nb(Xtr, ytr):
    nb = MultinomialNB()
    nb.fit(Xtr, ytr)
    return nb

def eval_classifier(model, Xte, yte, target_names=('Fake','Real')):
    y_pred = model.predict(Xte)
    acc = accuracy_score(yte, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(yte, y_pred, average='binary')
    cm = confusion_matrix(yte, y_pred)
    report = classification_report(yte, y_pred, target_names=target_names)
    return {'accuracy': acc, 'precision': p, 'recall': r, 'f1': f1, 'confusion_matrix': cm, 'report': report}

def predict_proba_safe(model, X):
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, 'decision_function'):
        scores = model.decision_function(X)
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
        return scores
    preds = model.predict(X)
    return preds.astype(float)


