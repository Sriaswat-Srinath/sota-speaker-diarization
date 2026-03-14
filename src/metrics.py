import os
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

def load_rttm(file_path):
    """Reads an RTTM file and parses annotations."""
    file_uri = os.path.basename(file_path).split('.')[0]
    annotation = Annotation(uri=file_uri)
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 8 and parts[0] == "SPEAKER":
                start_time = float(parts[3])
                duration = float(parts[4])
                annotation[Segment(start_time, start_time + duration)] = parts[7]
    return annotation

def evaluate_metrics(ground_truth_path, predicted_path):
    """Calculates the Diarization Error Rate (DER)."""
    reference = load_rttm(ground_truth_path)
    hypothesis = load_rttm(predicted_path)
    
    der_metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
    der_dict = der_metric(reference, hypothesis, detailed=True)
    overall_der = abs(der_metric(reference, hypothesis))
    
    print("-" * 40)
    print(f"Diarization Error Rate (DER): {overall_der:.2%}")
    if der_dict['total'] > 0:
        print(f"  - False Alarms:       {abs(der_dict['false alarm'] / der_dict['total']):.2%}")
        print(f"  - Missed Detection:   {abs(der_dict['missed detection'] / der_dict['total']):.2%}")
        print(f"  - Confusion:          {abs(der_dict['confusion'] / der_dict['total']):.2%}")
    print("-" * 40)
    
    return overall_der, der_dict
