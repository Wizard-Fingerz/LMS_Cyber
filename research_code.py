# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

from joblib import dump
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
import torch
import kagglehub
import time
import os
from sklearn import metrics
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np  # linear algebra
import pandas as pd  # data processing, CSV file I/O (e.g. pd.read_csv)

# cleaner output
import warnings
warnings.filterwarnings("ignore")


# Visuals
sns.set(style="whitegrid")

# Models and Utils


# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory


# Download/Verify dataset using kagglehub
print("Downloading/Verifying dataset using kagglehub...")
DATA_DIR = kagglehub.dataset_download("mrwellsdavid/unsw-nb15")
print(f"Dataset path: {DATA_DIR}")

# Load data

# Load data using dynamic path from kagglehub
FEATURE_NAMES_FILE = os.path.join(DATA_DIR, "NUSW-NB15_features.csv")

# Feature names
feature_names = pd.read_csv(FEATURE_NAMES_FILE, encoding='cp1252')

# Total dataset files
DATA_FILES = [os.path.join(
    DATA_DIR, f"UNSW-NB15_{i}.csv") for i in range(1, 5)]

# Load and combine data
dfs = []
for i, f in enumerate(DATA_FILES, 1):
    if os.path.exists(f):
        print(f"Loading {f}...")
        part = pd.read_csv(f, header=None)
        dfs.append(part)
    else:
        print(f"Warning: {f} not found.")

first_part, sec_part, third_part, fourth_part = dfs

# Attack Events
EVENTS_FILE = os.path.join(DATA_DIR, "UNSW-NB15_LIST_EVENTS.csv")
events_list = pd.read_csv(EVENTS_FILE)

# Feature names and description
feature_names

feature_names["Name"] = feature_names["Name"].replace(
    "ct_src_ ltm", "ct_src_ltm")

# Shape of each part
print("Shape : ", first_part.shape)
print("Shape : ", sec_part.shape)
print("Shape : ", third_part.shape)
print("Shape : ", fourth_part.shape)

# preview of data (one part)
first_part.head()

# preview of data (one part)
sec_part.head()

# preview of data (one part)
third_part.head()

# preview of data (one part)
fourth_part.head()

# LIST_EVENTS (list of all attack events)
events_list.head()

# Setting column names for the dataset
first_part.columns = feature_names["Name"]
sec_part.columns = feature_names["Name"]
third_part.columns = feature_names["Name"]
fourth_part.columns = feature_names["Name"]

# Combining data
df = pd.concat([first_part, sec_part, third_part,
               fourth_part], ignore_index=True)

df

# Shape of data (after combining all parts)
df.shape

# characteristics of the dataset
df.info(memory_usage="deep")

# Summary Metrics
df.describe().T

# Categorical and numerical features in the data.
print("No.of categorical columns :", len(df.select_dtypes(["object"]).columns))
print("No.of numerical features in the data :", len(
    df.select_dtypes(["int", "float"]).columns))

# Null values on columns
print("Columns with missing values and count: ")
df.isna().sum()[df.isna().sum() > 0]

df["ct_flw_http_mthd"].value_counts(dropna=False)

# http requests , with null verifyig the destination port and protocol
df.loc[df["ct_flw_http_mthd"].isna(), ["dsport", "proto"]]

# http request and the http protocol
df.loc[(df["ct_flw_http_mthd"].isna()) & (df["proto"] == "http"),
       ["dsport", "proto"]]["proto"].value_counts()

df.loc[df["ct_flw_http_mthd"].isna(), ["Label"]].value_counts()

# Filling the null of ct_flw_http_mthd
df["ct_flw_http_mthd"] = df["ct_flw_http_mthd"].fillna(0)
# Converting the format from float to int
df["ct_flw_http_mthd"] = df["ct_flw_http_mthd"].astype(int)

df["is_ftp_login"].value_counts(dropna=False)

df[df["is_ftp_login"].isna()]["dsport"].value_counts().head(20)

df[df["dsport"] == 21]["is_ftp_login"].value_counts(dropna=False)

df.loc[df["is_ftp_login"].isna(), ["Label"]].value_counts()

# Filling the null values
df["is_ftp_login"] = df["is_ftp_login"].fillna(0)
df["is_ftp_login"] = (df["is_ftp_login"] > 0).astype(int)

df["attack_cat"].value_counts(dropna=False)

print("Count :", df[(df["attack_cat"].isna()) & (df["Label"] == 0)].shape[0])

# Filling null of attack_cat with "Nothing"
df["attack_cat"] = df["attack_cat"].fillna("Normal")
df["attack_cat"] = df["attack_cat"].str.lower()

df.head()

# Verfiying if the missing are filled
df.isna().sum()

print("No.of categorical or discrete Features: ", len(
    df.select_dtypes(["object", "int"]).columns))

df.select_dtypes(["object", "int"]).columns

for col in df.select_dtypes(["object", "int"]).columns:
    print(f"\nUnique values of {col}.")
    print(df[col].unique())
    print(f"\n Total no.of unique values in {col} = {df[col].nunique()}.")
    print("\n", "-"*45)

# Columns to be dropped
df = df.drop(columns=["srcip", "dstip", "sport", "dsport",
                      "stcpb", "dtcpb", "Stime", "Ltime"])

df.head()

# Verifying the case of "-" with label = 0

mask = (df["service"] == "-") & (df["Label"] == 0)
print(df[mask][["service", "proto", "Label"]]["proto"].value_counts())

# Verifying the case of "-" with label = 1

mask = (df["service"] == "-") & (df["Label"] == 1)
print(df[mask][["service", "proto", "Label"]]["proto"].value_counts())

df["service"] = df["service"].replace("-", "other")

df["service"].value_counts()

df["ct_ftp_cmd"] = df["ct_ftp_cmd"].replace(
    [" ", "0", "1", "2", "4"], [0, 0, 1, 2, 4])

df["ct_ftp_cmd"].value_counts()

df["attack_cat"].value_counts()

df["attack_cat"] = df["attack_cat"].replace([' fuzzers ', ' fuzzers', ' reconnaissance ', 'backdoors', ' shellcode '],
                                            ['fuzzers', 'fuzzers', 'reconnaissance', 'backdoor', 'shellcode'])


print("No.of uniques : ", df["attack_cat"].nunique())
print("Uniques: ", df["attack_cat"].unique())

df.select_dtypes(["float64"]).describe().T

# Columns that is of int and float , ie: Numerical : discrete & continues
selected_columns = np.concatenate((["sbytes", "dbytes", "smeansz", "dmeansz", "res_bdy_len", "sloss", "dloss"],
                                   df.select_dtypes("float").columns))
selected_columns

plt.figure(figsize=(20, 16))
for i, col in enumerate(selected_columns, 1):

    plt.subplot(6, 3, i)
    sns.boxplot(data=df, x=col)

plt.tight_layout()
plt.show()

# State column
count_df = df['state'].value_counts().reset_index()
count_df.columns = ['state', 'count']
fig = px.bar(count_df, x="state", y='count', text='count',
             title="Countplot of States",  color="state")
fig.show()

# service

count_df = df['service'].value_counts().reset_index()
count_df.columns = ['service', 'count']
fig = px.bar(count_df, x="service", y='count', text='count',
             title="Countplot of Service",  color="service")
fig.show()

# Top 10 protocol in the data

count_df = df['proto'].value_counts().reset_index()[:10]
count_df.columns = ['protocol', 'count']

fig = px.bar(count_df, x='protocol', y='count', text='count',
             title="Countplot of top-10 protocols",  color="protocol")

fig.show()


# numerical feature columns
cb_numerical_features = ['Spkts', 'Dpkts', 'trans_depth', 'ct_state_ttl', 'ct_flw_http_mthd', 'ct_ftp_cmd',
                         'ct_srv_src', 'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm']

plt.figure(figsize=(20, 16))
for i, col in enumerate(cb_numerical_features, 1):

    plt.subplot(5, 3, i)
    sns.kdeplot(data=df, x=col, fill=True)

plt.tight_layout()
plt.show()


# is_ftp_login
count_df = df['is_ftp_login'].value_counts().reset_index()
count_df.columns = ['is_ftp_login', 'count']
fig = px.bar(count_df, x="is_ftp_login", y='count', text='count',
             title="Countplot of is_ftp_login",  color="is_ftp_login", width=800, height=500)
fig.update_coloraxes(showscale=False)
fig.show()


# is_sm_ips_ports
count_df = df['is_sm_ips_ports'].value_counts().reset_index()
count_df.columns = ['is_sm_ips_ports', 'count']
fig = px.bar(count_df, x="is_sm_ips_ports", y='count', text='count',
             title="Countplot of is_sm_ips_ports",  color="is_sm_ips_ports", width=800, height=500)
fig.update_coloraxes(showscale=False)
fig.show()

# attack category

count_df = df['attack_cat'].value_counts().reset_index()
count_df.columns = ['attack_cat', 'count']
fig = px.bar(count_df, x="attack_cat", y='count', text='count',
             title="Countplot of attack_cat",  color="attack_cat")
fig.show()

# Label Distribution pie chart
label_map = {0: "Normal", 1: "Attack"}
# mapped for visualization purpose
df['Label'] = df['Label'].map(label_map)


fig = px.pie(
    df,
    names='Label',
    title='Distribution of Network Traffic (Normal vs Attack)',
    hole=0.4,
    width=900,
    height=600
)

fig.update_traces(
    textinfo='percent+label',
    pull=[0, 0.05]
)

fig.update_layout(
    legend_title_text='Traffic Type'
)

fig.show()

# Additional imports for more ML models

# Neural Network and BERT Enhancement Logic
device = torch.device(
    'cuda') if torch.cuda.is_available() else torch.device('cpu')
BERT_MODEL_NAME = 'distilbert-base-uncased'


def row_to_text(row):
    """
    Converts a dataset row into a natural language description for BERT.
    """
    text = (
        f"Network flow using {row['proto']} protocol and {row['service']} service. "
        f"State is {row['state']}. "
        f"Duration: {row.get('dur', 0):.4f}s. "
        f"Source sent {int(row.get('Spkts', 0))} packets and {int(row.get('sbytes', 0))} bytes. "
        f"Destination sent {int(row.get('Dpkts', 0))} packets and {int(row.get('dbytes', 0))} bytes. "
        f"Service source count: {int(row.get('ct_srv_src', 0))}. "
        f"Destination load: {row.get('Dload', 0):.2f}."
    )
    return text


class SecurityDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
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


def train_bert_epoch(model, data_loader, optimizer, device):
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


def eval_bert_model(model, data_loader, device):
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


def run_bert_experiment(df_sample, epochs=3, batch_size=16):
    """
    Runs the BERT enhancement strategy on a sample of the data.
    """
    print(f"\nStarting BERT Enhancement Experiment using {device}...")

    # Pre-check for necessary columns
    required_cols = ['proto', 'service', 'state', 'Label']
    if not all(col in df_sample.columns for col in required_cols):
        print("Error: DataFrame sample missing required columns for BERT conversion.")
        return

    # 1. Convert tabular data to text
    print("Converting tabular features to text descriptions...")
    df_sample['text'] = df_sample.apply(row_to_text, axis=1)

    # 2. Split data
    X_train_txt, X_test_txt, y_train_txt, y_test_txt = train_test_split(
        df_sample['text'].values, df_sample['Label'].values, test_size=0.2, random_state=42
    )

    # 3. Initialize Tokenizer and Model
    print(f"Loading {BERT_MODEL_NAME}...")
    tokenizer = DistilBertTokenizer.from_pretrained(BERT_MODEL_NAME)
    model = DistilBertForSequenceClassification.from_pretrained(
        BERT_MODEL_NAME, num_labels=2)
    model = model.to(device)

    # 4. Create DataLoaders
    train_dataset = SecurityDataset(X_train_txt, y_train_txt, tokenizer)
    test_dataset = SecurityDataset(X_test_txt, y_test_txt, tokenizer)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    # 5. Optimizer
    optimizer = AdamW(model.parameters(), lr=2e-5)

    # 6. Training Loop
    for epoch in range(epochs):
        print(f"Epoch {epoch + 1}/{epochs}")
        train_acc, train_loss = train_bert_epoch(
            model, train_loader, optimizer, device)
        print(f"Train loss: {train_loss:.4f}, Accuracy: {train_acc:.4f}")

        val_acc, val_loss, y_pred, y_true = eval_bert_model(
            model, test_loader, device)
        print(f"Val loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")

    # Final Evaluation
    print("\nFinal BERT Performance:")
    print(metrics.classification_report(y_true, y_pred))

# Model comparison function


def compare_models(X_train, y_train, X_test, y_test, models_dict, task_type='binary'):
    """
    Compare multiple ML models and return results

    Parameters:
    -----------
    X_train, y_train: Training data
    X_test, y_test: Test data
    models_dict: Dictionary of model names and model instances
    task_type: 'binary' or 'multiclass'

    Returns:
    --------
    results_df: DataFrame with model comparison results
    """
    results = []

    for name, model in models_dict.items():
        print(f"\n{'='*60}")
        print(f"Training {name}...")
        print(f"{'='*60}")

        start_time = time.time()

        # Scale data for models that need it
        if name in ['SVM', 'Logistic Regression', 'KNN', 'Naive Bayes']:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # Train model
            model.fit(X_train_scaled, y_train)
            train_time = time.time() - start_time

            # Predictions
            y_pred = model.predict(X_test_scaled)
        else:
            # Train model
            model.fit(X_train, y_train)
            train_time = time.time() - start_time

            # Predictions
            y_pred = model.predict(X_test)

        # Calculate metrics
        accuracy = metrics.accuracy_score(y_test, y_pred)

        if task_type == 'binary':
            precision = metrics.precision_score(
                y_test, y_pred, average='binary')
            recall = metrics.recall_score(y_test, y_pred, average='binary')
            f1 = metrics.f1_score(y_test, y_pred, average='binary')
        else:
            precision = metrics.precision_score(
                y_test, y_pred, average='weighted')
            recall = metrics.recall_score(y_test, y_pred, average='weighted')
            f1 = metrics.f1_score(y_test, y_pred, average='weighted')

        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Training Time (s)': train_time
        })

        print(
            f"✓ {name} completed - Accuracy: {accuracy:.4f}, F1: {f1:.4f}, Time: {train_time:.2f}s")

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('F1-Score', ascending=False)

    return results_df


transformed_df = df.copy()

# Columns to be transformed
log_cols = [
    'sbytes', 'dbytes', 'Spkts', 'Dpkts', 'smeansz', 'dmeansz', 'res_bdy_len',
    'sloss', 'dloss', 'dur',
    'Sload', 'Dload', 'Sjit', 'Djit',
    'Sintpkt', 'Dintpkt',
    'tcprtt', 'synack', 'ackdat',
    'ct_srv_src', 'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm',
    'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm'
]

for col in log_cols:
    transformed_df[col] = np.log1p(transformed_df[col])

transformed_df[log_cols].head()

# Taking the top 5 protocol
top_protocols = transformed_df["proto"].value_counts().reset_index()[:5]

top_protocols

transformed_df["proto"].value_counts()

selected_protocols = transformed_df['proto'].where(
    transformed_df['proto'].isin(top_protocols["proto"]), 'other')

transformed_df["proto"] = selected_protocols

transformed_df["proto"].value_counts()

count_df = transformed_df['proto'].value_counts().reset_index()
count_df.columns = ['protocol', 'count']

fig = px.bar(count_df, x='protocol', y='count', text='count',
             title="Countplot of top-10 protocols",  color="protocol")

fig.show()


selected_columns = ["Spkts", "Dpkts", "Sload", "Dload"]

plt.figure(figsize=(15, 10))
for i, col in enumerate(selected_columns, 1):

    plt.subplot(2, 2, i)
    plt.title(f"{col} vs Label")
    sns.boxplot(data=transformed_df, x="Label", y=col)

    plt.xticks(ticks=[0, 1], labels=["Normal", "Attack"])


plt.tight_layout(pad=3)
plt.show()

selected_columns = ['ct_srv_src', 'ct_dst_ltm', 'ct_src_ltm', 'ct_dst_src_ltm']

plt.figure(figsize=(15, 10))
for i, col in enumerate(selected_columns, 1):

    plt.subplot(2, 2, i)
    plt.title(f"{col} vs Label", fontsize=12)
    sns.boxplot(data=transformed_df, x="Label", y=col)
    plt.xticks(ticks=[0, 1], labels=["Normal", "Attack"])


plt.tight_layout(pad=3)
plt.show()

selected_columns = ["dur", "Sintpkt", "Dintpkt"]

plt.figure(figsize=(15, 6))
for i, col in enumerate(selected_columns, 1):

    plt.subplot(1, 3, i)
    plt.title(f"{col} vs Label", fontsize=12)
    sns.boxplot(data=transformed_df, x="Label", y=col)
    plt.xticks(ticks=[0, 1], labels=["Normal", "Attack"])


plt.tight_layout(pad=3)
plt.show()

plt.figure(figsize=(10, 5))

# is_sm_ips_ports
plt.subplot(1, 2, 1)
ax1 = sns.countplot(data=transformed_df, x="is_sm_ips_ports", hue="Label")
plt.title("is_sm_ips_ports vs Label")

handles, labels = ax1.get_legend_handles_labels()
ax1.legend(handles, ["Normal", "Attack"], title="Traffic Type")

# is_ftp_login
plt.subplot(1, 2, 2)
ax2 = sns.countplot(data=transformed_df, x="is_ftp_login", hue="Label")
plt.title("is_ftp_login vs Label")

handles, labels = ax2.get_legend_handles_labels()
ax2.legend(handles, ["Normal", "Attack"], title="Traffic Type")

plt.subplots_adjust(wspace=0.4)
plt.show()


features = ["Spkts", "Sload", "dur", "ct_srv_src", "ct_dst_ltm"]

profile = transformed_df.groupby("attack_cat")[features].median()

plt.figure(figsize=(10, 6))
sns.heatmap(profile, annot=True, fmt=".2f", cmap="viridis", linewidths=0.5)

plt.title("Behavioral Profiles by Attack Category (Log-Transformed Medians)")
plt.xlabel("Features")
plt.ylabel("Attack Category")
plt.tight_layout()
plt.show()

# taking out sample for a
sample_df = transformed_df.sample(50000, random_state=42)


# Plot
fig = px.scatter(
    sample_df,
    x="smeansz",
    y="Sload",
    color="Label",
    title="Mean Source Packet Size vs Source Load",
    labels={
        "smeansz": "Mean Source Packet Size",
        "Sload": "Source Load",
        "Label_name": "Traffic Class"
    }
)

fig.update_layout(
    template="plotly_white",
    legend_title_text="Traffic Class"
)

fig.show()


fig = px.scatter(
    sample_df,
    x="Sintpkt",
    y="Spkts",
    color="Label",
    title="Source Inter-Packet Time vs Packet Count by Traffic Class",
    labels={
        "Sintpkt": "Source interpacket arrival time",
        "Spkts": "Source to Destination packet count",
        "Label_name": "Traffic Class"
    }
)

fig.update_layout(
    template="plotly_white",
    legend_title_text="Traffic Class"
)

fig.show()


fig = px.scatter(
    sample_df,
    x="sbytes",
    y="dbytes",
    color="Label",
    title="Source vs Destination Byte Volume by Traffic Class",
    labels={
        "sbytes_log": "Source Bytes",
        "dbytes_log": "Destination Bytes",
        "Label_name": "Traffic Class"
    }
)

fig.update_layout(
    template="plotly_white",
    legend_title_text="Traffic Class"
)

fig.show()

fig = px.scatter(
    sample_df,
    x="sbytes",
    y="dbytes",
    size="Spkts",
    color="attack_cat",
    title="Directional Byte Asymmetry and Volume by Traffic Class",
    labels={
        "x": "Source Bytes",
        "y": "Destination Bytes"
    }
)
fig.update_layout(template="plotly_white")
fig.show()

fig = px.scatter(
    sample_df,
    x="Sintpkt",
    y="Sload",
    size="Spkts",
    color="Label",
    title="Timing, Load, and Volume Characteristics by Traffic Class",
    labels={
        "x": "Inter-packet Time",
        "y": "Source Load",
        "Label_name": "Traffic Class"
    }
)
fig.update_layout(template="plotly_white")
fig.show()

transformed_df[["state", "service", "proto", "attack_cat", "Label"]]

# Reversing Label column
# Transformed df
transformed_df["Label"] = transformed_df["Label"].map({
    "Normal": 0,
    "Attack": 1
}).astype(int)

# Original df
df["Label"] = df["Label"].map({
    "Normal": 0,
    "Attack": 1
}).astype(int)

# Encoding categorical features

# Dictionary to store the label encoders
label_encoders = {}

# categorical features
categorical_features = ["service", "state", "proto"]

for col in categorical_features:
    le = LabelEncoder()
    transformed_df[col] = le.fit_transform(transformed_df[col])
    label_encoders[col] = le


# attack_cat
attack_le = LabelEncoder()
transformed_df["attack_cat"] = attack_le.fit_transform(
    transformed_df["attack_cat"])
label_encoders["attack_cat"] = attack_le

# encoded classes
print("Service: ", label_encoders["service"].classes_)
print("\nState: ", label_encoders["state"].classes_)
print("\nProtocol: ", label_encoders["proto"].classes_)
print("\nAttack Category: ", label_encoders["attack_cat"].classes_)

# Attack classes :  saved classes according to encoded labels.
attack_classes = {}
for i, acat in enumerate(label_encoders["attack_cat"].classes_, 0):
    attack_classes[i] = acat

attack_classes


def plot_spearman_corr(df, cols, title):
    plt.figure(figsize=(12, 10))
    corr = df[cols].corr(method='spearman')
    sns.heatmap(
        corr,
        cmap='mako',
        center=0,
        annot=True,
        linewidths=0.5
    )
    plt.title(title)
    plt.show()


block_volume = [
    'sbytes', 'dbytes',
    'Spkts', 'Dpkts',
    'Sload', 'Dload',
    'smeansz', 'dmeansz',
    'sloss', 'dloss'
]

plot_spearman_corr(
    transformed_df,
    block_volume + ['Label'],
    "Spearman Correlation – Traffic Volume Features"
)

block_timing = [
    'dur',
    'Sjit', 'Djit',
    'Sintpkt', 'Dintpkt',
    'tcprtt', 'synack', 'ackdat',
    'trans_depth', 'res_bdy_len'
]

plot_spearman_corr(
    transformed_df,
    block_timing + ['Label'],
    "Spearman Correlation – Timing & Latency Features"
)

block_behavior = [
    'ct_srv_src', 'ct_srv_dst',
    'ct_src_ltm', 'ct_dst_ltm',
    'ct_src_dport_ltm',
    'ct_dst_sport_ltm',
    'ct_dst_src_ltm',
    'ct_state_ttl',
    'ct_flw_http_mthd',
    'ct_ftp_cmd'
]

plot_spearman_corr(
    transformed_df,
    block_behavior + ['Label'],
    "Spearman Correlation – Behavioral Aggregation Features"
)

block_proto = [
    'proto', 'state', 'service',
    'sttl', 'dttl',
    'swin', 'dwin',
    'is_sm_ips_ports',
    'is_ftp_login'
]

plot_spearman_corr(
    transformed_df,
    block_proto + ['Label'],
    "Spearman Correlation – Protocol & State Features"
)

plt.figure(figsize=(8, 5))
corr = transformed_df[["Label", "attack_cat"]].corr(method="spearman")
sns.heatmap(
    corr,
    cmap='mako',
    center=0,
    annot=True,
    linewidths=0.5
)
plt.title("Spearman Correlation - Label & attack_cat")
plt.show()

# Model Evaluation metrics


def ReportEncapsulator(y_test, y_pred):

    accuracy = metrics.accuracy_score(y_test, y_pred)  # Accuracy score
    precision = metrics.precision_score(
        y_test, y_pred, average="macro")  # Precision score
    recall = metrics.recall_score(
        y_test, y_pred, average="macro")  # Recall score
    f1 = metrics.f1_score(y_test, y_pred, average="macro")  # F1 Score
    classification_report = metrics.classification_report(
        y_test, y_pred)  # Classification Report

    # Confusion matrix
    cf_matrix = metrics.confusion_matrix(y_test, y_pred)
    sns.heatmap(cf_matrix, annot=True, fmt="d", cbar=False, cmap="Blues",
                xticklabels=np.unique(y_test),
                yticklabels=np.unique(y_test))
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.show()

    print("\n======================================================")
    print(f"\nAccuracy Score : {accuracy:.3f}")
    print(f"Precision Score : {precision:.3f}")
    print(f"Recall Score : {recall:.3f}")
    print(f"F1 Score : {f1:.3f}")
    print("\nClassification Report : \n", classification_report)
    print("\n======================================================\n")


# Data Splitting
features = transformed_df.drop(columns=["Label", "attack_cat"])
X = features
y_label = transformed_df["Label"]

X_train, X_test, y_train, y_test = train_test_split(X, y_label, test_size=0.2,
                                                    stratify=y_label,  random_state=42)

# Shape of Train - Test data
print("Shape of X-Train: ", X_train.shape)
print("Shape of X-Test: ", X_test.shape)
print("Shape of y-train: ",  y_train.shape)
print("Shape of y-test: ", y_test.shape)

rf_bin = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf_bin.fit(X_train, y_train)

y_pred = rf_bin.predict(X_test)

ReportEncapsulator(y_test, y_pred)

# Prepare attack-only data
# Filter attack-only samples
df_attack = transformed_df[transformed_df["Label"] == 1].copy()

X_attack = df_attack.drop(columns=["Label", "attack_cat"])
y_attack = df_attack["attack_cat"]

# Splitting data
Xa_train, Xa_test, ya_train, ya_test = train_test_split(
    X_attack, y_attack, test_size=0.2, stratify=y_attack, random_state=42
)

# Shape
print("Shape of Xa-Train: ", Xa_train.shape)
print("Shape of ya-train: ", ya_train.shape)

# ======================================================
# MODEL COMPARISON (Multi-Model)
# ======================================================
print("\n" + "="*60)
print("RUNNING MULTI-MODEL COMPARISON")
print("="*60)

comparison_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=10),
    "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42),
    "Naive Bayes": GaussianNB(),
    "KNN": KNeighborsClassifier()
}

# Run comparison on a sample for speed (optional)
X_comp_sample, _, y_comp_sample, _ = train_test_split(
    X_train, y_train, train_size=50000, stratify=y_train, random_state=42
)

comparison_results = compare_models(
    X_comp_sample, y_comp_sample, X_test, y_test, comparison_models)

print("\n--- Model Comparison Summary ---")
print(comparison_results)

# ======================================================
# BERT ENHANCEMENT EXPERIMENT
# ======================================================
print("\n" + "="*60)
print("RUNNING BERT ENHANCEMENT EXPERIMENT")
print("="*60)

# Run on a small sample for demonstration (BERT is slow)
bert_sample_df = df.sample(2000, random_state=42)
# Ensure Label is numeric
bert_sample_df['Label'] = bert_sample_df['Label'].map(
    {'Normal': 0, 'Attack': 1}).fillna(bert_sample_df['Label'])
bert_sample_df['Label'] = bert_sample_df['Label'].astype(int)

run_bert_experiment(bert_sample_df, epochs=2, batch_size=8)
print("Shape of Xa-Train: ", Xa_train.shape)
print("Shape of Xa-Test: ", Xa_test.shape)
print("Shape of ya-train: ",  ya_train.shape)
print("Shape of ya-test: ", ya_test.shape)

rf_multi = RandomForestClassifier(
    n_estimators=400,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)
rf_multi.fit(Xa_train, ya_train)

y_pred = rf_multi.predict(Xa_test)

ReportEncapsulator(ya_test, y_pred)

# saved model and data


dump(
    {
        "binary_model": rf_bin,
        "multiclass_model": rf_multi,
        "binary_features": features,
        "multiclass_features": df_attack,
        "attack_cat_encoded_labels": attack_classes
    },
    "rf_models_bundle.joblib"
)
