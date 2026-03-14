import json

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# SOTA Speaker Diarization Pipeline (2025/2026)\n",
                "## Pyannote 3.1 + WhisperX (Tightly-Coupled Hybrid System)\n",
                "\n",
                "This notebook is configured to run on a **T4 GPU**. \n",
                "Before running, ensure your runtime matches: `Runtime > Change runtime type > Hardware accelerator: T4 GPU`.\n"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!nvidia-smi"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 1. Install Deep Learning Dependencies"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!pip install -q \"torch~=2.8.0\" \"torchaudio~=2.8.0\" \"torchvision\"\n",
                "!pip install -q torchcodec\n",
                "!pip install -q pyannote.audio\n",
                "!pip install -q git+https://github.com/m-bain/whisperx.git"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 2. CRITICAL: Restart the Colab Runtime\n",
                "> **STOP HERE!** Because we installed new versions of `numpy` and `torchaudio`, Google Colab's background environment is now out of sync. \n",
                "> \n",
                "> You MUST go to the top menu and click **Runtime > Restart session** before running the next cell. If you skip this step, you will get a nasty `ImportError`."
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3. Download the VoxConverse Dataset\n",
                "This downloads a standard benchmark dataset for overlapping speech diarization into your Colab environment."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "os.makedirs(\"voxconverse/audio\", exist_ok=True)\n",
                "os.makedirs(\"voxconverse/labels\", exist_ok=True)\n",
                "\n",
                "!wget -nc https://www.robots.ox.ac.uk/~vgg/data/voxconverse/data/voxconverse_dev_wav.zip\n",
                "!unzip -q -o voxconverse_dev_wav.zip -d voxconverse/audio\n",
                "\n",
                "!git clone https://github.com/joonson/voxconverse.git voxconverse_repo\n",
                "!cp -r voxconverse_repo/dev/* voxconverse/labels/"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 4. End-to-End Execution (Core Diarization, Evaluation, and WhisperX)\n",
                "This cell runs the entire Pyannote and WhisperX logic natively in Colab using pure Python, managing GPU memory smoothly so the T4 doesn't crash!"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import os\n",
                "import glob\n",
                "import json\n",
                "import torch\n",
                "import whisperx\n",
                "import gc\n",
                "from pyannote.audio import Pipeline\n",
                "from pyannote.core import Annotation, Segment\n",
                "from pyannote.metrics.diarization import DiarizationErrorRate\n",
                "from whisperx.diarize import DiarizationPipeline\n",
                "\n",
                "# --------------------------------------------\n",
                "# AUTHENTICATION AND HARDWARE SETUP\n",
                "# --------------------------------------------\n",
                "os.environ[\"HF_TOKEN\"] = \"your_huggingface_token_here\"\n",
                "\n",
                "device = \"cuda\" if torch.cuda.is_available() else \"cpu\"\n",
                "\n",
                "# --------------------------------------------\n",
                "# HELPER FUNCTIONS\n",
                "# --------------------------------------------\n",
                "def load_rttm(file_path):\n",
                "    file_uri = os.path.basename(file_path).split('.')[0]\n",
                "    annotation = Annotation(uri=file_uri)\n",
                "    with open(file_path, \"r\") as f:\n",
                "        for line in f:\n",
                "            parts = line.strip().split()\n",
                "            if len(parts) >= 8 and parts[0] == \"SPEAKER\":\n",
                "                start_time = float(parts[3])\n",
                "                duration = float(parts[4])\n",
                "                annotation[Segment(start_time, start_time + duration)] = parts[7]\n",
                "    return annotation\n",
                "\n",
                "def evaluate_metrics(ground_truth_path, predicted_path):\n",
                "    reference = load_rttm(ground_truth_path)\n",
                "    hypothesis = load_rttm(predicted_path)\n",
                "    \n",
                "    der_metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)\n",
                "    der_dict = der_metric(reference, hypothesis, detailed=True)\n",
                "    overall_der = abs(der_metric(reference, hypothesis))\n",
                "    \n",
                "    print(\"-\" * 40)\n",
                "    print(f\"Diarization Error Rate (DER): {overall_der:.2%}\")\n",
                "    print(f\"  - False Alarms:       {abs(der_dict['false alarm'] / der_dict['total']):.2%}\")\n",
                "    print(f\"  - Missed Detection:   {abs(der_dict['missed detection'] / der_dict['total']):.2%}\")\n",
                "    print(f\"  - Confusion:          {abs(der_dict['confusion'] / der_dict['total']):.2%}\")\n",
                "    print(\"-\" * 40)\n",
                "\n",
                "# --------------------------------------------\n",
                "# MODEL LOADING\n",
                "# --------------------------------------------\n",
                "print(f\"Loading standalone Pyannote 3.1 Pipeline on {device}...\")\n",
                "pyannote_pipeline = Pipeline.from_pretrained(\"pyannote/speaker-diarization-3.1\")\n",
                "pyannote_pipeline.to(torch.device(device))\n",
                "\n",
                "print(f\"Loading WhisperX internal Diarization Pipeline...\")\n",
                "whisperx_diarization_pipeline = DiarizationPipeline(device=device)\n",
                "\n",
                "# --------------------------------------------\n",
                "# EXECUTION PIPELINE\n",
                "# --------------------------------------------\n",
                "audio_files = sorted(glob.glob(\"voxconverse/audio/*.wav\"))[:3]\n",
                "\n",
                "output_dir = \"/content/drive/MyDrive/Colab_Diarization_project\"\n",
                "os.makedirs(output_dir, exist_ok=True)\n",
                "\n",
                "for audio_path in audio_files:\n",
                "    base = os.path.basename(audio_path).split('.')[0]\n",
                "    out_rttm = f\"{output_dir}/{base}.rttm\"\n",
                "    out_transcript = f\"{output_dir}/{base}_transcript.json\"\n",
                "    ref_rttm = f\"voxconverse/labels/{base}.rttm\"\n",
                "    \n",
                "    print(f\"\\n{'='*50}\\nProcessing {base}...\\n{'='*50}\")\n",
                "    \n",
                "    print(\"\\n--- 1. Generating RTTM (For DER Evaluation) ---\")\n",
                "    diarization = pyannote_pipeline(audio_path)\n",
                "    with open(out_rttm, \"w\") as f:\n",
                "        diarization.write_rttm(f)\n",
                "        \n",
                "    if os.path.exists(ref_rttm):\n",
                "        print(\"\\n--- 2. Evaluating Diarization vs Ground Truth ---\")\n",
                "        evaluate_metrics(ref_rttm, out_rttm)\n",
                "        \n",
                "    print(\"\\n--- 3. Generating Final Speaker-Attributed Transcript ---\")\n",
                "    \n",
                "    print(\"Loading WhisperX Large-v2 Model...\")\n",
                "    model = whisperx.load_model(\"large-v2\", device, compute_type=\"float16\")\n",
                "    \n",
                "    audio_data = whisperx.load_audio(audio_path)\n",
                "    print(\"Transcribing audio...\")\n",
                "    result = model.transcribe(audio_data, batch_size=16)\n",
                "    language = result[\"language\"]\n",
                "    \n",
                "    # Free VRAM explicitly before loading alignment\n",
                "    del model \n",
                "    gc.collect()\n",
                "    torch.cuda.empty_cache()\n",
                "    \n",
                "    print(f\"Loading Alignment Model for {language}...\")\n",
                "    model_a, metadata = whisperx.load_align_model(language_code=language, device=device)\n",
                "    print(\"Performing Forced Alignment...\")\n",
                "    result = whisperx.align(result[\"segments\"], model_a, metadata, audio_data, device, return_char_alignments=False)\n",
                "    \n",
                "    # Free VRAM explicitly before final diarization projection\n",
                "    del model_a \n",
                "    gc.collect()\n",
                "    torch.cuda.empty_cache()\n",
                "    \n",
                "    print(\"Projecting Diarization onto Word Timestamps...\")\n",
                "    diarize_segments = whisperx_diarization_pipeline(audio_path)\n",
                "    final_result = whisperx.assign_word_speakers(diarize_segments, result)\n",
                "    \n",
                "    print(f\"Saving standard speaker-attributed transcript to {out_transcript}\")\n",
                "    with open(out_transcript, \"w\", encoding=\"utf-8\") as f:\n",
                "        json.dump(final_result, f, indent=4, ensure_ascii=False)\n",
                "        \n",
                "    print(f\"Successfully analyzed {base}!\")\n"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.12"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open("/home/user/Documents/speech dataset/SOTA_Diarization_Colab.ipynb", "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=4)
