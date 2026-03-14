import os
import pandas as pd
import matplotlib.pyplot as plt
from src.config import OUTPUT_DIR

def plot_diarization_results(results_list):
    """
    Generates diagnostic charts for diarization performance.
    results_list: List of dicts with keys: 'File Name', 'DER (%)', 'False Alarm', 'Missed Detection', 'Confusion'
    """
    if not results_list:
        print("No results to plot.")
        return

    df = pd.DataFrame(results_list)
    df = df.set_index('File Name')
    
    # Calculate average DER
    average_der = df['DER (%)'].mean()
    
    # ----------------------------------------------------
    # PLOT 1: Overall Diarization Error Rate (Bar Chart)
    # ----------------------------------------------------
    plt.figure(figsize=(10, 6))
    bars = plt.bar(df.index, df['DER (%)'], color='#2b5c8f', edgecolor='black', alpha=0.8)
    
    plt.axhline(y=average_der, color='#e74c3c', linestyle='--', linewidth=2, label=f'Avg DER ({average_der:.2f}%)')
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.15, f'{yval:.2f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
    plt.xlabel('Audio File', fontsize=12, fontweight='bold')
    plt.ylabel('Diarization Error Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Diarization Error Rate (DER) Across Test Files', fontsize=16, fontweight='bold', pad=15)
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    overall_chart_path = os.path.join(OUTPUT_DIR, 'der_overall_chart.png')
    plt.savefig(overall_chart_path, dpi=300)
    print(f"Overall DER chart saved to {overall_chart_path}")
    plt.close()

    # ----------------------------------------------------
    # PLOT 2: Error Contribution Breakdown (Stacked Bar)
    # ----------------------------------------------------
    df_errors = df[['False Alarm', 'Missed Detection', 'Confusion']]
    colors = ['#f1c40f', '#e74c3c', '#95a5a6'] 
    
    ax = df_errors.plot(kind='bar', stacked=True, figsize=(11, 6), color=colors, edgecolor='black', alpha=0.85)
    plt.xlabel('Audio File', fontsize=12, fontweight='bold')
    plt.ylabel('Error Contribution (%)', fontsize=12, fontweight='bold')
    plt.title('DER Breakdown: False Alarm vs Missed Detection vs Confusion', fontsize=16, fontweight='bold', pad=15)
    plt.xticks(rotation=45)
    plt.legend(title='Error Type', loc='upper right')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    breakdown_chart_path = os.path.join(OUTPUT_DIR, 'der_stacked_breakdown.png')
    plt.savefig(breakdown_chart_path, dpi=300)
    print(f"Error breakdown chart saved to {breakdown_chart_path}")
    plt.close()
