import os
import argparse
import glob
from pathlib import Path
from src.config import DATA_DIR, OUTPUT_DIR
from src.pipeline import run_inference
from src.metrics import evaluate_metrics
from src.visualization import plot_diarization_results

def main():
    parser = argparse.ArgumentParser(description="State-of-the-Art Speaker Diarization and Transcription")
    parser.add_argument("--audio", type=str, help="Path to a specific audio file to process.")
    parser.add_argument("--batch", action="store_true", help="Process all audio files in the data directory.")
    parser.add_argument("--eval", action="store_true", help="Evaluate against Ground Truth RTTM if available.")
    parser.add_argument("--plot", action="store_true", help="Generate performance charts (requires --eval).")
    
    args = parser.parse_args()

    if not args.audio and not args.batch:
        parser.error("Please specify either --audio <path> or --batch to run.")

    audio_files = []
    if args.audio:
        audio_files.append(args.audio)
    
    if args.batch:
        audio_dir = Path(DATA_DIR) / "audio"
        audio_files.extend(glob.glob(f"{audio_dir}/*.wav"))
        if not audio_files:
            print(f"No .wav files found in {audio_dir}.")
            print("To download the default VoxConverse dataset, run `python src/data_loader.py`")

    evaluation_results = []

    # Run inference loop
    for audio_path in sorted(audio_files):
        base_name = os.path.basename(audio_path).split('.')[0]
        out_rttm = os.path.join(OUTPUT_DIR, f"{base_name}.rttm")
        out_transcript = os.path.join(OUTPUT_DIR, f"{base_name}_transcript.json")
        ref_rttm = os.path.join(DATA_DIR, "labels", f"{base_name}.rttm")

        if not os.path.exists(audio_path):
            print(f"File not found: {audio_path}")
            continue

        try:
            run_inference(audio_path, out_rttm, out_transcript)

            if args.eval:
                if os.path.exists(ref_rttm):
                    print(f"\nEvaluating {base_name} against ground truth...")
                    overall_der, der_dict = evaluate_metrics(ref_rttm, out_rttm)
                    
                    if args.plot:
                        evaluation_results.append({
                            'File Name': base_name,
                            'DER (%)': overall_der * 100,
                            'False Alarm': (der_dict['false alarm'] / der_dict['total']) * 100 if der_dict['total'] > 0 else 0,
                            'Missed Detection': (der_dict['missed detection'] / der_dict['total']) * 100 if der_dict['total'] > 0 else 0,
                            'Confusion': (der_dict['confusion'] / der_dict['total']) * 100 if der_dict['total'] > 0 else 0
                        })
                else:
                    print(f"Ground truth RTTM not found for evaluation: {ref_rttm}")
                    
        except Exception as e:
            print(f"An error occurred while processing {audio_path}: {e}")

    if args.plot and evaluation_results:
        print("\nGenerating performance diagnostic charts...")
        plot_diarization_results(evaluation_results)

if __name__ == "__main__":
    main()
