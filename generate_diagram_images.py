import zlib
import base64
import requests
import os


def kroki_encode(data):
    # Kroki uses zlib compression followed by base64 encoding (URL safe)
    compressed = zlib.compress(data.encode('utf-8'), 9)
    return base64.urlsafe_b64encode(compressed).decode('utf-8')


diagrams = {
    "System_Architecture": """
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
""",
    "Pipeline_Flowchart": """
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

    subgraph Training_Loop ["Training & Eval"]
        LE --> S1[Train/Test Split 80/20]
        S1 --> RFB[RF Binary Fit n=300]
        S1 --> RFM[RF Multi Fit n=400]
        
        PB --> BT[row_to_text Conversion]
        BT --> BE[DistilBERT Training]
    end

    subgraph Output ["Serialization"]
        RFB & RFM & BE --> JD[joblib.dump Bundle]
    end
""",
    "Research_Experiment_Workflow": """
graph LR
    EDA[1. EDA & Correlation] --> Bench[2. Benchmarking]
    Bench --> Exp[3. BERT Enhancement]
    Exp --> Selection[4. Model Selection]
    Selection --> Deployment[5. Joblib Export]
    Exp -.-> EDA
"""
}


def download_diagrams():
    base_url = "https://kroki.io/mermaid/png/"
    for name, code in diagrams.items():
        encoded = kroki_encode(code)
        url = base_url + encoded
        print(f"Downloading {name} from Kroki...")
        try:
            response = requests.get(url)
            if response.status_code == 200:
                filename = f"{name}.png"
                with open(filename, 'wb') as f:
                    f.write(response.content)
                print(f"Successfully saved {filename}")
            else:
                print(f"Failed to download {name}: {response.status_code}")
        except Exception as e:
            print(f"Error downloading {name}: {e}")


if __name__ == "__main__":
    download_diagrams()
