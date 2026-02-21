# Structural Reverse Engineering: Computational Workflow Analysis

This report provides a low-level structural analysis of the `research_code.py` system, mapping the exact computational paths and implementation details.

## A. Execution Flow Tree (Traced Sequential Log)

1.  **[Init] Environment Configuration (L1-43)**
    *   Import dependencies: `sklearn`, `transformers`, `torch`, `xgboost`, `plotly`, `seaborn`.
2.  **[Ingestion] Data Acquisition Path (L49-115)**
    *   Invoke `kagglehub.dataset_download` -> `DATA_DIR`.
    *   Load metadata `NUSW-NB15_features.csv` (L58).
    *   **Loop:** Load 4 partitions `UNSW-NB15_{1..4}.csv` via `pd.read_csv` (L66).
    *   Dynamic column assignment using `feature_names["Name"]` (L108).
    *   Horizontal concatenation: `pd.concat` -> `df` (L114).
3.  **[Proc] Deterministic Cleaning Block (L134-222)**
    *   Conditional fill: `ct_flw_http_mthd` -> fillna(0) -> cast(int).
    *   Boolean logic: `is_ftp_login` -> fillna(0) -> threshold(>0) -> cast(int).
    *   Target regularization: `attack_cat` -> fillna("Normal") -> lower().
    *   Feature Pruning: `drop(columns=[srcip, dstip, sport, dsport, stcpb, dtcpb, Stime, Ltime])`.
    *   Categorical Mapping: `service` ("-" -> "other"), `ct_ftp_cmd` (strings -> dict mapping).
4.  **[Eng] Mathematical Transformation Block (L582-612)**
    *   Dataset cloning: `transformed_df = df.copy()`.
    *   **Iteration:** Vectorized `np.log1p` applied to 26 identified continuous columns (L595).
    *   Protocol Binning: Frequency check (`value_counts`) -> Top 5 retained, others binned as "other".
5.  **[Enc] Label Logic & Encoding (L803-832)**
    *   Binary Target Mapping: "Normal" -> 0, "Attack" -> 1.
    *   Categorical Encoding: `LabelEncoder` fit/transform on `service`, `state`, `proto`, `attack_cat`.
6.  **[ML-Binary] Classification Pipeline I (L967-991)**
    *   Feature Isolation: `X = transformed_df.drop(["Label", "attack_cat"])`.
    *   Splitting: `train_test_split` (test_size=0.2, stratify=Label, random_state=42).
    *   Initialization: `RandomForestClassifier(n_estimators=300, class_weight='balanced')`.
    *   Training: `rf_bin.fit(X_train, y_train)`.
    *   Evaluation: `ReportEncapsulator` call (Accuracy, Precision, Recall, F1, Confusion Matrix).
7.  **[ML-Multi] Classification Pipeline II (L995-1066)**
    *   Data Forking: Filter `transformed_df` for `Label == 1`.
    *   Sub-Splitting: 80/20 train-test split for `attack_cat` target.
    *   **Benchmarking Loop (`compare_models` L506):**
        *   Iterate `models_dict` (LR, DT, RF, XGB, NB, KNN).
        *   **Conditional:** `if name in [SVM, LR, KNN, NB]` -> `StandardScaler.fit_transform`.
        *   Model training (`fit`), prediction (`predict`), and per-model metric aggregation.
    *   Production Training: `rf_multi.fit(Xa_train, ya_train)` (n=400, balanced).
8.  **[NLP-Exp] BERT Enhancement Strategy (L338-501, L1037-1050)**
    *   Conversion: `df.apply(row_to_text)` -> Natural Language narratives.
    *   Tokenization: `DistilBertTokenizer` with `max_length=128`.
    *   Execution: `run_bert_experiment`.
    *   **Loop (Epochs):**
        *   `train_bert_epoch`: Iterate `DataLoader` -> Forward Pass -> Loss `.backward()` -> `.step()`.
        *   `eval_bert_model`: Torch `.no_grad()` inference -> Validation metrics.
9.  **[Out] System Serialization (L1071-1080)**
    *   Binary & Multiclass models + metadata dumped to `rf_models_bundle.joblib`.

---

## B. Layered Architecture Breakdown

### 1. Data Layer
*   **Source:** UNSW-NB15 Raw CSVs.
*   **Variable:** `first_part` ... `fourth_part` (Dataframes).
*   **Action:** Ingestion and monolithic unification.

### 2. Preprocessing Layer
*   **Cleaning:** `fillna`, `astype`, `drop`.
*   **Scaling:** `np.log1p` (Logarithmic normalizing).
*   **Encoding:** `LabelEncoder` (Numeric vectorization).

### 3. Model Layer
*   **Ensemble A:** 300-Estimator RF (Binary Gatekeeper).
*   **Ensemble B:** 400-Estimator RF (Multiclass Categorizer).
*   **Transformer:** DistilBERT pre-trained backbone.
*   **Benchmark Suite:** 6-model comparison array.

### 4. Optimization & Evaluation Layer
*   **Optimizer:** `AdamW` (L486) for BERT path.
*   **Metrics:** Macro-averaged F1, Precision, Recall via `ReportEncapsulator`.
*   **Diagnosis:** Spearman correlation block heatmaps (L848-931).

---

## C. Detailed Mermaid.js Diagram (Logic Flow)

```mermaid
graph TD
    subgraph Data_Load ["Data Ingestion"]
        DS[KaggleHub Download] --> L1[Load CSV 1-4]
        L1 --> CN[Concat PD]
    end

    subgraph Cleaning ["Preprocessing & Scrubbing"]
        CN --> N1{Nulls Present?}
        N1 -->|Yes| F1[Fill ct_flw_http_mthd=0]
        F1 --> F2[Fill is_ftp_login=0]
        F2 --> F3[Fill attack_cat=Normal]
        F3 --> DR[Drop srcip, dstip, port, timestamp]
    end

    subgraph Engineering ["Feature Engineering Logic"]
        DR --> LT[Log Transformation log1p]
        LT --> PB[Protocol Binning Top 5]
        PB --> LE[Label Encoding Categoricals]
    end

    subgraph Split_Point ["Execution Branching"]
        LE --> S1[Train/Test Split 80/20]
        S1 --> P1[Binary RF Path]
        S1 --> P2[Multiclass RF Path]
        PB --> P3[BERT Experiment Path]
    end

    subgraph Training_Loop ["Training & Eval"]
        P1 --> RFB[RF Binary Fit n=300]
        P2 --> COMP[Compare Models Loop]
        COMP --> |For Each Model| SC{Needs Scaling?}
        SC --> |Yes| SS[StandardScaler]
        SC -->|No| MF[Model.fit]
        MF --> RFM[RF Multi Fit n=400]
        
        P3 --> BT[row_to_text Conversion]
        BT --> BL{Epoch Loop 1..N}
        BL --> BE[train_bert_epoch]
        BE --> BV[eval_bert_model]
        BV --> BL
    end

    subgraph Output ["Serialization"]
        RFB & RFM & COMP --> JD[joblib.dump Bundle]
    end
```

---

## D. Detailed Graphviz DOT Diagram

```dot
digraph G {
    rankdir=LR;
    splines=ortho;
    node [shape=box, fontname="Helvetica"];

    subgraph cluster_data {
        label = "Data Habitat";
        style=dashed;
        "KaggleHub" -> "CSV Partitions" -> "Concatenated DF";
    }

    subgraph cluster_proc {
        label = "Processing Habitat";
        color=blue;
        "Concatenated DF" -> "Impute/Scrub";
        "Impute/Scrub" -> "Log1p Transform";
        "Log1p Transform" -> "Label Encoding";
    }

    subgraph cluster_model {
        label = "Model Multi-Environment";
        "Label Encoding" -> "Stratified Splitter";
        "Stratified Splitter" -> "Binary RF (300 est)";
        "Stratified Splitter" -> "Attack Filter" -> "Multiclass RF (400 est)";
        
        "Log1p Transform" -> "Narrative Generator" -> "Transformer Head";
    }

    subgraph cluster_eval {
        label = "Evaluation Habitat";
        color=green;
        "Binary RF (300 est)" -> "ReportEncapsulator";
        "Multiclass RF (400 est)" -> "ReportEncapsulator";
        "Transformer Head" -> "Classification Report";
    }

    "ReportEncapsulator" -> "Binary RF (300 est)" [label="Feedback", style=dotted];
}
```

---

## E. Component-to-Code Mapping Table

| Diagram Node | Logical Component | Function/Method/Block | Line Ref (Approx) |
| :--- | :--- | :--- | :--- |
| **Ingestion** | Data Loading | API Ingest & Concat | L49 - L115 |
| **NH** | Null Handling | `fillna()` heuristics | L148 - L173 |
| **FT** | Scaling | `np.log1p()` Vectorized | L585 - L598 |
| **TX** | Textualization | `row_to_text(row)` | L338 - L351 |
| **RF1** | Binary Model | `rf_bin` Initialization | L980 - L985 |
| **RF2** | Multiclass Model | `rf_multi` Initialization | L1056 - L1061 |
| **BERT** | Deep Learning | `run_bert_experiment()` | L449 - L501 |
| **Bench** | Comparisons | `compare_models()` | L506 - L579 |
| **RE** | Evaluations | `ReportEncapsulator()` | L936 - L963 |
| **Dump** | Serialization | `joblib.dump()` bundle | L1071 - L1080 |

---

## F. Tensor Shape Trace (BERT Path)

*   **Raw Observation:** 1 Row (approx. 45 features).
*   **Narrative:** 1 String (average 150-250 characters).
*   **Tokenization:** 
    *   `input_ids`: `[1, 128]` (Batch, Seq_Len).
    *   `attention_mask`: `[1, 128]`.
*   **Model Backbone:** `DistilBertForSequenceClassification`.
*   **Linear Head Output:** `[1, 2]` (Logits for Binary: Normal/Attack).
*   **Final Predictor:** `torch.max(logits, dim=1)` -> Scalar integer.
