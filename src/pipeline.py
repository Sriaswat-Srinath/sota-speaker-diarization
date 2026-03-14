import os
import json
import gc
import torch
import whisperx
from pyannote.audio import Pipeline
from whisperx.diarize import DiarizationPipeline
from src.config import HF_TOKEN

def run_inference(audio_path, output_rttm, output_transcript):
    """Runs the complete end-to-end diarization and transcription pipeline."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "float32"

    print(f"Loading Pyannote 3.1 Pipeline on {device}...")
    pyannote_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1", use_auth_token=HF_TOKEN
    )
    pyannote_pipeline.to(torch.device(device))

    print("Loading WhisperX internal Diarization Pipeline...")
    whisperx_diarization_pipeline = DiarizationPipeline(device=device, use_auth_token=HF_TOKEN)

    print(f"\\n{'='*50}\\nProcessing {audio_path}...\\n{'='*50}")

    print("\\n--- 1. Generating RTTM (For Evaluation) ---")
    diarization = pyannote_pipeline(audio_path)
    with open(output_rttm, "w") as f:
        diarization.write_rttm(f)

    # Free up memory explicitly if needed
    del pyannote_pipeline
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\\n--- 2. Generating Transcript using WhisperX ---")
    print("Loading WhisperX Large-v2 Model...")
    model = whisperx.load_model("large-v2", device, compute_type=compute_type)

    audio_data = whisperx.load_audio(audio_path)
    print("Transcribing audio...")
    result = model.transcribe(audio_data, batch_size=16 if device == "cuda" else 4)
    language = result["language"]

    # Free VRAM explicitly before loading alignment model
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Loading Alignment Model for {language}...")
    model_a, metadata = whisperx.load_align_model(language_code=language, device=device)
    print("Performing Forced Alignment...")
    result = whisperx.align(
        result["segments"], model_a, metadata, audio_data, device, return_char_alignments=False
    )

    # Free VRAM explicitly before final diarization projection
    del model_a
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\\n--- 3. Projecting Diarization onto Word Timestamps ---")
    diarize_segments = whisperx_diarization_pipeline(audio_path)
    final_result = whisperx.assign_word_speakers(diarize_segments, result)

    print(f"Saving speaker-attributed transcript to {output_transcript}")
    with open(output_transcript, "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=4, ensure_ascii=False)

    print(f"Successfully finished processing {audio_path}!")
