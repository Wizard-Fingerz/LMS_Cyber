# Methodology: Multi-Layered Cyber-Threat Detection Framework

This document details the reverse-engineered methodology implemented in the provided machine learning research codebase.

## 1. Formal Methodology (PhD Level)

### 1.1 Research Paradigm
The proposed system implements a hybrid analytical framework for Network Intrusion Detection (NIDS), leveraging the **UNSW-NB15** dataset. The architecture adopts a dual-stage hierarchical classification strategy, augmented by a novel **Tabular-to-Text Narrative Transformation** for semantic feature enhancement via Transformer models.

### 1.2 Data Acquisition and Feature Preprocessing
The pipeline begins with dynamic dataset retrieval utilizing the `kagglehub` API, ensuring reproducibility. The raw telemetry, comprising four distinct CSV partitions, is unified into a monolithic corpus. 

**Preprocessing Heuristics:**
- **Missing Value Imputation:** Zero-fill strategies were applied to conditional features (`ct_flw_http_mthd`, `is_ftp_login`), while the `attack_cat` target variable was regularized by assigning "Normal" to null observations.
- **Dimensionality Reduction:** High-cardinality identifiers of low predictive value (e.g., `srcip`, `dstip`, `Stime`) were pruned to prevent over-fitting and reduce computational complexity.
- **Categorical Regularization:** Protocol feature `proto` underwent frequency-based binning, where rare protocols were aggregated into a residual "other" class to improve model generalization.

### 1.3 Feature Engineering and Transformation
To address the highly skewed distribution of network traffic metrics (e.g., `sbytes`, `dur`, `Sload`), a logarithmic transformation ($\log(x+1)$) was systematically applied to 26 continuous features. This normalization stabilizes variance and aligns the feature space closer to a Gaussian distribution, facilitating more robust convergence during the training of linear and distance-based classifiers.

### 1.4 System Architecture: The Dual-Stage Classifier
The core methodology implements a **Hierarchical Ensemble Framework**:
1.  **Stage I (Binary Classification):** A Random Forest ensemble ($n=300$) acts as a gatekeeper, distinguishing between "Normal" traffic and "Attack" events. A `balanced` class weighting strategy is employed to mitigate the inherent class imbalance in network logs.
2.  **Stage II (Multiclass Categorization):** Samples identified as anomalies in Stage I are passed to a second-tier Random Forest ($n=400$), which classifies the specific threat vector (e.g., Fuzzers, Reconnaissance, Backdoor) based on the learned behavioral profiles.

### 1.5 Experimental NLP Enhancement
Parallel to the ensemble pipeline, the framework explores **Semantic Feature Embedding** by converting tabular flow records into natural language narratives (e.g., *"Network flow using tcp protocol... State is FIN..."*). These descriptions are ingested by a fine-tuned **DistilBERT** Transformer model, evaluating the efficacy of pre-trained linguistic knowledge in detecting subtle network deviations.

---

## 2. Structured Pipeline Breakdown

| Stage | Component | Technical Implementation |
| :--- | :--- | :--- |
| **Ingestion** | Data Loader | `kagglehub` retrieval, `pandas` concatenation |
| **Cleaning** | Null Handler | Boolean-constrained fillna, categorical mapping |
| **Transform** | Feature Scaler | Multi-column `np.log1p` transformation |
| **NLP Prep** | Textualization | `row_to_text` function (String template generation) |
| **Validation** | Data Splitter | Stratified 80/20 train-test split |
| **Training I** | Binary Model | RandomForest (Balanced), 300 estimators |
| **Training II**| Multiclass Model| RandomForest (Balanced), 400 estimators |
| **Benchmarking**| Model Suite | Competitive evaluation (LR, DT, XGB, NB, KNN) |
| **Evaluation** | Metrics Engine| `ReportEncapsulator`: F1-Macro, Confusion Matrices |

---

## 3. System Architecture Diagrams

### 3.1 Mermaid.js (Pipeline Flowchart)
```mermaid
graph LR
    subgraph DataLayer ["Data Layer (UNSW-NB15)"]
        D1[Part 1] & D2[Part 2] & D3[Part 3] & D4[Part 4] --> UnifiedDF[Combined Dataset]
    end

    subgraph ProcessingLayer ["Processing & Engineering Layer"]
        UnifiedDF --> NH[Null Handling & Cleaning]
        NH --> FT[Log-Transformation (log1p)]
        FT --> LE[Label Encoding]
        FT --> TX[Tabular-to-Text Narrative Generation]
    end

    subgraph ModelLayer ["Model & Training Layer"]
        LE --> Split{Stratified Split}
        Split --> |Binary| RF1[Random Forest Binary]
        Split --> |Multi-class| RF2[Random Forest Multi-class]
        TX --> BERT[DistilBERT Fine-tuning]
        Split --> Bench[Benchmark Suite: XGB, KNN, NB, LR]
    end

    subgraph EvaluationLayer ["Evaluation Layer"]
        RF1 & RF2 & BERT & Bench --> RE[ReportEncapsulator Metrics]
        RE --> CM[Confusion Matrix]
        RE --> CC[Spearman Correlation Profiling]
    end

    subgraph FeedbackLayer ["Iterative Loops"]
        RE -.-> |Validation Feedback| RF1
        RE -.-> |Error Analysis| FT
    end
```

### 3.2 Graphviz DOT Code
```dot
digraph G {
    rankdir=LR;
    node [shape=box, style=filled, color=lightblue];
    
    subgraph cluster_0 {
        label = "Data Layer";
        "UNSW-NB15 CSVs" -> "Pandas Dataframe";
    }
    
    subgraph cluster_1 {
        label = "Processing Layer";
        "Pandas Dataframe" -> "Null Imputation";
        "Null Imputation" -> "Log Scaling (log1p)";
        "Log Scaling (log1p)" -> "Feature Encoding";
    }
    
    subgraph cluster_2 {
        label = "Model Layer";
        "Feature Encoding" -> "Stratified Split";
        "Stratified Split" -> "RF gatekeeper (Binary)";
        "RF gatekeeper (Binary)" -> "RF classifier (Multiclass)" [label="Attack Path"];
        "Log Scaling (log1p)" -> "Natural Language Narratives" -> "DistilBERT Enhancement";
    }
    
    subgraph cluster_3 {
        label = "Evaluation Layer";
        "RF classifier (Multiclass)" -> "Macro F1 / Precision / Recall";
        "DistilBERT Enhancement" -> "Accuracy Check";
    }
    
    "Macro F1 / Precision / Recall" -> "RF gatekeeper (Binary)" [style=dashed, label="Metric feedback"];
}
```

### 3.3 LaTeX/TikZ Description
For reproduction in a LaTeX-based thesis or publication, use a horizontal TikZ layout:
1.  **Nodes:** Define stylized rectangles for `Data`, `Processing`, `Encoder`, `Models`, and `Metrics`.
2.  **Flow:** Use `draw [->]` for the main pipeline from left to right.
3.  **Branching:** Create a fork at the `Split` node leading to `Binary RF` and `Multiclass RF`.
4.  **Parallel Path:** Place the `NLP Narrative` path below the main numerical path to show the enhancement strategy.
5.  **Feedback:** Use a dashed curved arrow from the `Metrics` node back to the `Training` node to represent evaluation checkpoints.

---

## 4. Research Experiment Workflow

1.  **Exploratory Data Analysis (EDA):** Spearman correlation profiling across functional blocks (Volume, Timing, Behavior, Protocol).
2.  **Benchmark Phase:** Comparative training of six distinct architectures using scaled numerical features.
3.  **Experimental Phase:** DistilBERT narrative classification to test linguistic feature extraction.
4.  **Serialization:** Hardcopy storage of the dual-model ensemble and feature metadata via `joblib`.
