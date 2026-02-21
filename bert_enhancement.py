import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
import time
import os

# ==========================================
# CONFIGURATION
# ==========================================
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
MODEL_NAME = 'distilbert-base-uncased'
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5

def row_to_text(row):
    """
    Converts a dataset row into a natural language description.
    This allows BERT to capture the semantic relationships between features.
    """
    text = (
        f"Network flow using {row['proto']} protocol and {row['service']} service. "
        f"State is {row['state']}. "
        f"Duration: {row['dur']:.4f}s. "
        f"Source sent {int(row['Spkts'])} packets and {int(row['sbytes'])} bytes. "
        f"Destination sent {int(row['Dpkts'])} packets and {int(row['dbytes'])} bytes. "
        f"Service source count: {int(row['ct_srv_src'])}. "
        f"Destination load: {row['Dload']:.2f}."
    )
    return text

class SecurityDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]

        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            return_token_type_ids=False,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt',
        )

        return {
            'text': text,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def train_epoch(model, data_loader, optimizer, device):
    model.train()
    losses = []
    correct_predictions = 0

    for d in data_loader:
        input_ids = d["input_ids"].to(device)
        attention_mask = d["attention_mask"].to(device)
        labels = d["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss
        logits = outputs.logits

        _, preds = torch.max(logits, dim=1)
        correct_predictions += torch.sum(preds == labels)
        losses.append(loss.item())

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return correct_predictions.double() / len(data_loader.dataset), np.mean(losses)

def eval_model(model, data_loader, device):
    model.eval()
    losses = []
    correct_predictions = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for d in data_loader:
            input_ids = d["input_ids"].to(device)
            attention_mask = d["attention_mask"].to(device)
            labels = d["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            logits = outputs.logits

            _, preds = torch.max(logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            losses.append(loss.item())
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return correct_predictions.double() / len(data_loader.dataset), np.mean(losses), all_preds, all_labels

def main(df_sample):
    """
    Main function to run the BERT enhancement on a provided sample of the dataset.
    """
    print(f"Starting BERT Enhancement using {device}...")
    
    # 1. Convert tabular data to text
    print("Converting tabular features to text descriptions...")
    df_sample['text'] = df_sample.apply(row_to_text, axis=1)
    
    # 2. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df_sample['text'].values, df_sample['Label'].values, test_size=0.2, random_state=42
    )
    
    # 3. Initialize Tokenizer and Model
    tokenizer = DistilBertTokenizer.from_pretrained(MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    model = model.to(device)
    
    # 4. Create DataLoaders
    train_dataset = SecurityDataset(X_train, y_train, tokenizer, MAX_LEN)
    test_dataset = SecurityDataset(X_test, y_test, tokenizer, MAX_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
    
    # 5. Optimizer
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # 6. Training Loop
    best_accuracy = 0
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        train_acc, train_loss = train_epoch(model, train_loader, optimizer, device)
        print(f"Train loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")
        
        val_acc, val_loss, y_pred, y_true = eval_model(model, test_loader, device)
        print(f"Val loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")
        
        if val_acc > best_accuracy:
            torch.save(model.state_state(), 'best_bert_model.bin')
            best_accuracy = val_acc
            
    # Final Evaluation
    print("\nFinal BERT Performance:")
    print(classification_report(y_true, y_pred))
    
if __name__ == "__main__":
    # This block assumes the dataset is preprocessed by model_comparison.py
    # and passed here as a sample for the BERT PhD experiment.
    print("BERT Enhancement script ready.")
    print("To run this, you will need to install: pip install torch transformers")
    print("It is recommended to run this on a GPU-enabled environment.")
    
    # Note: In a real run, we would load the preprocessed data here.
    # For now, this serves as the implementation of your PhD strategy.
