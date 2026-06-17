"""
plot_results.py
Generates all figures for the environment-aware IDK cascades paper.
Place this script in the same folder as the 'results/' directory.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import sys

# Get the directory where this script is located
SCRIPT_DIR = Path(__file__).parent.absolute()
RESULTS_DIR = SCRIPT_DIR / 'results'
FIGS_DIR = SCRIPT_DIR / 'figures'

# Check if results folder exists
if not RESULTS_DIR.exists():
    print(f"ERROR: Results folder not found at {RESULTS_DIR}")
    print("Please make sure this script is in the same folder as the 'results/' directory.")
    sys.exit(1)

# Create figures folder
FIGS_DIR.mkdir(exist_ok=True)

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 10

# ----------------------------------------------------------------------
# Helper to read CSV skipping comment lines
# ----------------------------------------------------------------------
def read_csv_with_comments(filepath):
    """Read CSV file that may contain comment lines starting with '#'."""
    return pd.read_csv(filepath, comment='#')

# ----------------------------------------------------------------------
# 1. Profile plots: Execution time and success probability (clean vs degraded)
# ----------------------------------------------------------------------
def plot_profiles():
    df_clean = read_csv_with_comments(RESULTS_DIR / 'profile_clean.csv')
    df_degraded = read_csv_with_comments(RESULTS_DIR / 'profile_degraded.csv')
    
    # Add environment column
    df_clean['environment'] = 'Clean'
    df_degraded['environment'] = 'Degraded'
    df = pd.concat([df_clean, df_degraded], ignore_index=True)
    
    classifiers = df['classifier'].unique()
    
    # Figure 1: Execution time (C_i_ms)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df, x='classifier', y='C_i_ms', hue='environment', ax=ax)
    ax.set_title('Average Execution Time per Classifier')
    ax.set_ylabel('Time (ms)')
    ax.set_xlabel('Classifier')
    ax.legend(title='Environment')
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'fig1_execution_time.png', dpi=300)
    plt.close()
    
    # Figure 2: Success probability (P_i)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df, x='classifier', y='P_i', hue='environment', ax=ax)
    ax.set_title('Success Probability (P_i) per Classifier')
    ax.set_ylabel('Probability of non-IDK return')
    ax.set_xlabel('Classifier')
    ax.legend(title='Environment')
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'fig2_success_probability.png', dpi=300)
    plt.close()
    
    print("[OK] Profile plots saved.")

# ----------------------------------------------------------------------
# 2. Dependence heatmaps (P_B_given_A_fails) for clean and degraded
# ----------------------------------------------------------------------
def plot_dependence_heatmaps():
    dep_clean = read_csv_with_comments(RESULTS_DIR / 'dependence_clean.csv')
    dep_degraded = read_csv_with_comments(RESULTS_DIR / 'dependence_degraded.csv')
    
    # Pivot to matrix for heatmap
    for env, dep in [('Clean', dep_clean), ('Degraded', dep_degraded)]:
        # Create a matrix of P_B_given_A_fails with classifier_A as rows, classifier_B as columns
        matrix = dep.pivot(index='classifier_A', columns='classifier_B', values='P_B_given_A_fails')
        # Fill diagonal with 1.0 (self-dependence trivial)
        for c in matrix.columns:
            if c in matrix.index:
                matrix.loc[c, c] = 1.0
        # Ensure same order of rows and columns
        order = matrix.index.union(matrix.columns)
        matrix = matrix.reindex(index=order, columns=order)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(matrix, annot=True, fmt='.3f', cmap='RdBu_r', vmin=0, vmax=1, 
                    square=True, cbar_kws={'label': 'P(B succeeds | A fails)'}, ax=ax)
        ax.set_title(f'Conditional Success Probabilities – {env} Environment')
        ax.set_xlabel('Classifier B')
        ax.set_ylabel('Classifier A')
        plt.tight_layout()
        plt.savefig(FIGS_DIR / f'fig_dependence_{env.lower()}.png', dpi=300)
        plt.close()
    
    print("[OK] Dependence heatmaps saved.")

# ----------------------------------------------------------------------
# 3. Optimal cascades summary (bar chart of expected duration)
# ----------------------------------------------------------------------
def plot_optimal_cascades():
    df = read_csv_with_comments(RESULTS_DIR / 'optimal_cascades_summary.csv')
    
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.barplot(data=df, x='environment', y='expected_duration_no_deadline_ms', ax=ax)
    ax.set_title('Optimal Cascade Expected Duration')
    ax.set_ylabel('Expected time (ms)')
    ax.set_xlabel('Environment')
    
    # Add text annotations
    for i, row in df.iterrows():
        ax.text(i, row['expected_duration_no_deadline_ms'] + 0.1, 
                row['cascade_no_deadline'], ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'fig3_optimal_cascades.png', dpi=300)
    plt.close()
    
    print("[OK] Optimal cascades plot saved.")

# ----------------------------------------------------------------------
# 4. Final strategy comparison (bar chart with dual metrics)
# ----------------------------------------------------------------------
def plot_strategy_comparison():
    df = read_csv_with_comments(RESULTS_DIR / 'final_strategy_comparison.csv')
    
    # Melt for easier plotting
    df_melt = df.melt(id_vars=['strategy'], value_vars=['avg_time_ms', 'accuracy_pct'],
                      var_name='metric', value_name='value')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    
    # Time plot
    sns.barplot(data=df, x='strategy', y='avg_time_ms', ax=ax1, palette='Blues_d')
    ax1.set_title('Average Latency')
    ax1.set_ylabel('Time (ms)')
    ax1.set_xlabel('Strategy')
    ax1.tick_params(axis='x', rotation=15)
    
    # Accuracy plot
    sns.barplot(data=df, x='strategy', y='accuracy_pct', ax=ax2, palette='Greens_d')
    ax2.set_title('Classification Accuracy')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_xlabel('Strategy')
    ax2.tick_params(axis='x', rotation=15)
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'fig4_strategy_comparison.png', dpi=300)
    plt.close()
    
    # Also a grouped bar chart
    df_melt['metric'] = df_melt['metric'].map({'avg_time_ms': 'Avg Time (ms)', 'accuracy_pct': 'Accuracy (%)'})
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df_melt, x='strategy', y='value', hue='metric', ax=ax)
    ax.set_title('Adaptive vs Static Cascades')
    ax.set_ylabel('Value')
    ax.legend(title='Metric')
    ax.tick_params(axis='x', rotation=15)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'fig4b_strategy_grouped.png', dpi=300)
    plt.close()
    
    print("[OK] Strategy comparison plots saved.")

# ----------------------------------------------------------------------
# 5. Environment detector comparison (bar chart)
# ----------------------------------------------------------------------
def plot_detector_comparison():
    df = read_csv_with_comments(RESULTS_DIR / 'env_detector_comparison.csv')
    
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = sns.barplot(data=df, x='detector', y='accuracy_pct', palette='Oranges_d', ax=ax)
    ax.set_title('Environment Detector Accuracy')
    ax.set_ylabel('Accuracy (%)')
    ax.set_ylim(90, 101)
    
    # Add value labels on bars
    for bar in bars.patches:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{bar.get_height():.1f}%', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'fig5_detector_accuracy.png', dpi=300)
    plt.close()
    
    print("[OK] Detector comparison plot saved.")

# ----------------------------------------------------------------------
# 6. Perturbation margin comparison (optional)
# ----------------------------------------------------------------------
def plot_perturbation_margins():
    df = read_csv_with_comments(RESULTS_DIR / 'perturbation_flip_analysis.csv')
    
    # Plot margin_clean and margin_degraded as grouped bars
    df_melt = df.melt(id_vars=['pair'], value_vars=['margin_clean', 'margin_degraded'],
                      var_name='environment', value_name='margin')
    df_melt['environment'] = df_melt['environment'].map({'margin_clean': 'Clean', 'margin_degraded': 'Degraded'})
    
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df_melt, x='pair', y='margin', hue='environment', ax=ax)
    ax.set_title('Pairwise Ordering Margins (C_i/P_i differences)')
    ax.set_ylabel('Margin (larger = more stable ordering)')
    ax.set_xlabel('Classifier Pair (A vs B)')
    ax.legend(title='Environment')
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'fig6_perturbation_margins.png', dpi=300)
    plt.close()
    
    print("[OK] Perturbation margin plot saved.")

# ----------------------------------------------------------------------
# 7. Combined figure: Latency-Accuracy Pareto front
# ----------------------------------------------------------------------
def plot_pareto_front():
    df = read_csv_with_comments(RESULTS_DIR / 'final_strategy_comparison.csv')
    
    fig, ax = plt.subplots(figsize=(7, 5))
    # Scatter plot
    colors = {'always_clean_cascade': 'blue', 'always_degraded_cascade': 'red', 'adaptive': 'green'}
    markers = {'always_clean_cascade': 'o', 'always_degraded_cascade': 's', 'adaptive': 'D'}
    for strat in df['strategy']:
        row = df[df['strategy'] == strat].iloc[0]
        ax.scatter(row['avg_time_ms'], row['accuracy_pct'], 
                   label=strat, c=colors[strat], marker=markers[strat], s=100)
    
    # Draw dashed lines connecting points to show trade-off
    sorted_df = df.sort_values('avg_time_ms')
    ax.plot(sorted_df['avg_time_ms'], sorted_df['accuracy_pct'], 'k--', alpha=0.5, label='Pareto front')
    
    ax.set_xlabel('Average Latency (ms)')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Latency-Accuracy Trade-off')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.7)
    plt.tight_layout()
    plt.savefig(FIGS_DIR / 'fig7_pareto_front.png', dpi=300)
    plt.close()
    
    print("[OK] Pareto front plot saved.")

# ----------------------------------------------------------------------
# Main execution
# ----------------------------------------------------------------------
if __name__ == '__main__':
    print(f"Looking for results in: {RESULTS_DIR}")
    print("Generating plots from CSV results...")
    
    # List available CSV files for debugging
    csv_files = list(RESULTS_DIR.glob('*.csv'))
    print(f"Found {len(csv_files)} CSV files: {[f.name for f in csv_files]}")
    
    plot_profiles()
    plot_dependence_heatmaps()
    plot_optimal_cascades()
    plot_strategy_comparison()
    plot_detector_comparison()
    plot_perturbation_margins()
    plot_pareto_front()
    print(f"\nAll figures saved to {FIGS_DIR.absolute()}")