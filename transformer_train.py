import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, TrainingArguments, Trainer
import evaluate
import torch

def fine_tune_transformer(X_train, y_train, X_test, y_test, model_name='distilbert-base-uncased', epochs=2, batch_size=16, lr=2e-5):
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    def tokenize(batch):
        return tokenizer(batch['text'], truncation=True, max_length=512)

    train_ds = Dataset.from_dict({'text': list(X_train), 'label': list(map(int, y_train))})
    test_ds  = Dataset.from_dict({'text': list(X_test),  'label': list(map(int, y_test))})

    train_ds = train_ds.map(tokenize, batched=True)
    test_ds  = test_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    metric_acc = evaluate.load('accuracy')
    metric_f1 = evaluate.load('f1')
    metric_prec = evaluate.load('precision')
    metric_rec = evaluate.load('recall')

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            'accuracy': metric_acc.compute(predictions=preds, references=labels)['accuracy'],
            'precision': metric_prec.compute(predictions=preds, references=labels, average='binary')['precision'],
            'recall': metric_rec.compute(predictions=preds, references=labels, average='binary')['recall'],
            'f1': metric_f1.compute(predictions=preds, references=labels, average='binary')['f1'],
        }

    args = TrainingArguments(
        output_dir='runs/transformer',
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model='f1'
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )
    trainer.train()
    eval_results = trainer.evaluate()
    return tokenizer, model, trainer, eval_results

@torch.inference_mode()
def transformer_predict_proba(tokenizer, model, texts, batch_size=16):
    all_scores = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[:, 1]
        all_scores.extend(probs.detach().cpu().numpy().tolist())
    return np.array(all_scores)


