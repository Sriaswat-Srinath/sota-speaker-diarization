# 🎙️ SOTA Speaker Diarization & Transcription Pipeline

A cutting-edge, end-to-end pipeline for highly accurate speaker diarization and transcription, tightly coupling **Pyannote Audio 3.1** and **WhisperX**. 

This robust solution allows you to process overlapping speech effortlessly and manages GPU memory dynamically for optimized local or server inference.

---

## ✨ Features
- **Highly Accurate Diarization**: Leverages the latest Pyannote 3.1 standalone models.
- **Word-Level Precision**: Employs WhisperX (Large-v2) for robust transcription and forced alignment.
- **Memory Optimized**: Explicit VRAM management efficiently utilizes consumer-grade GPUs (e.g., T4/RTX series) preventing out-of-memory errors.
- **Comprehensive Evaluation**: Modular built-in metrics suite automatically calculates the Diarization Error Rate (DER) against ground truth datasets.
- **Diagnostic Visualizations**: Generate detailed performance charts (overall DER and error breakdown) to visualize model precision across files.

---

## 🛠️ Architecture
```
.
├── notebooks/                 # Original Jupyter/Colab experimentation notebooks
├── data/                      # Local storage for datasets and reference RTTM logic
├── diarization_output/        # Auto-generated transcripts (.json) and metrics (.rttm)
├── src/
│   ├── config.py              # Environment configuration and secrets management
│   ├── data_loader.py         # Utility to fetch the VoxConverse dataset 
│   ├── metrics.py             # Internal algorithms evaluating DER precision
│   └── pipeline.py            # The core Pyannote + WhisperX orchestration logic
├── main.py                    # Ergonomic Command Line Interface (CLI)
├── requirements.txt           # Python environment dependencies
└── .env.example               # Template for configuration secrets
```

---

## 🚀 Getting Started

### 1. Requirements & Installation
Create an isolated Python environment (Python 3.10+ recommended), and install dependencies.
```bash
# Clone the repository
git clone https://github.com/Sriaswat-Srinath/sota-speaker-diarization.git
cd sota-speaker-diarization

# Install dependencies
pip install -r requirements.txt
```

### 2. Environment Configuration
You will need a Read-Access HuggingFace Token to download the Pyannote models. 
1. Copy the environment template:
   ```bash
   cp .env.example .env
   ```
2. Insert your HuggingFace token in `.env`:
   ```env
   HF_TOKEN=hf_your_token_here
   ```

### 3. Fetch Mock Dataset (Optional)
If you wish to benchmark the pipeline against standard data, you can download the **VoxConverse** dataset.
```bash
python src/data_loader.py
```

---

## 💻 Usage 
Use the unified CLI application to run transcriptions directly.

**Process a single local audio file:**
```bash
python main.py --audio data/audio/sample.wav
```

**Batched Pipeline Execution (with evaluation and plotting):**
```bash
# Processes everything in your data/audio directory, evaluates against ground truth, and generates charts
python main.py --batch --eval --plot
```

## 📊 Outputs
All analytical metrics and visualizations are saved into the `diarization_output/` folder.
- `*_transcript.json`: Contains absolute word-level timestamps matched intimately with corresponding speaker IDs.
- `*.rttm`: The standard segmentation output for integration into independent reporting frameworks.
- `der_overall_chart.png`: A bar chart comparing DER across all processed files.
- `der_stacked_breakdown.png`: A stacked bar chart showing the composition of errors (False Alarm, Missed Detection, Confusion).

---
> Engineered locally for maximum scalability. 🚀
