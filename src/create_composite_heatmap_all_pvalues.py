"""
Create a composite heatmap showing best p-values across all maxlag specifications.
This version extracts ALL p-values (including non-significant) from the model results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import pickle
from matplotlib.colors import LogNorm

# Add src to path to import modules
sys.path.insert(0, str(Path(__file__).parent))

from granger_causality_pipeline_refactored import GrangerCausalityAnalyzer, AnalysisConfig
from confs import *

def extract_all_pvalues_from_models(response_var='Bank_Rate_diff', maxlags=[1,2,3,4,5,6]):
    """
    Extract all p-values and significance information from Granger causality models for all maxlag specifications.
    Returns: {
        'pvalues': {variable: {lag: {maxlag: pvalue}}},
        'significance': {variable: {lag: {maxlag: 'Bonferroni'|'FDR'|'Uncorrected'|None}}}
    }
    """
    all_pvalues = {}
    all_significance = {}  # Track which are Bonferroni/FDR/Uncorrected significant
    
    # Initialize analyzer with config from confs.py
    config = AnalysisConfig.from_confs()
    analyzer = GrangerCausalityAnalyzer(config)
    
    # Get all predictor variables
    data_file = Path(config.data_dir) / config.file_name
    df = pd.read_csv(data_file)
    
    # Get all _diff columns (predictor variables)
    all_vars = [col for col in df.columns if col.endswith('_diff') and col != f'{response_var}']
    
    print(f"Extracting p-values for {len(all_vars)} variables across maxlags {maxlags}...")
    
    # Load and prepare data once
    data, search_terms, response_column = analyzer.load_and_prepare_data()
    if data is None:
        print("Failed to load data")
        return {}
    
    # Filter search terms
    filtered_columns = analyzer.perform_data_diagnostics(data, search_terms)
    search_terms = filtered_columns[:config.max_terms] if config.max_terms else filtered_columns
    
    for maxlag in maxlags:
        print(f"  Processing maxlag {maxlag}...")
        try:
            # Prepare data with lagged variables for this maxlag
            df_processed, response_lags, all_lags, search_terms_simple = analyzer.prepare_merged_data(
                data, search_terms, response_column, maxlag
            )
            
            if df_processed is None:
                print(f"    Failed to prepare data for maxlag {maxlag}")
                continue
            
            # Perform Granger causality test
            results = analyzer.perform_granger_causality_test(
                df_processed, response_lags, all_lags, response_column
            )
            
            if results is None:
                print(f"    Granger causality test failed for maxlag {maxlag}")
                continue
            
            # Extract p-values and significance from term_significance_by_lag
            if hasattr(results, 'term_significance_by_lag'):
                bonferroni_terms = set(results.significant_bonferroni)
                fdr_terms = set(results.significant_fdr)
                uncorrected_terms = set(results.significant_uncorrected)
                
                for var, lags_dict in results.term_significance_by_lag.items():
                    if var not in all_pvalues:
                        all_pvalues[var] = {}
                        all_significance[var] = {}
                    for lag, pval in lags_dict.items():
                        if lag not in all_pvalues[var]:
                            all_pvalues[var][lag] = {}
                            all_significance[var][lag] = {}
                        
                        all_pvalues[var][lag][maxlag] = pval
                        
                        # Determine significance level for this variable-lag combination
                        # Check if this specific lag's p-value makes it significant
                        if var in bonferroni_terms and pval < results.bonferroni_threshold:
                            all_significance[var][lag][maxlag] = 'Bonferroni'
                        elif var in fdr_terms and pval < config.alpha_level:
                            all_significance[var][lag][maxlag] = 'FDR'
                        elif var in uncorrected_terms and pval < config.alpha_level:
                            all_significance[var][lag][maxlag] = 'Uncorrected'
                        else:
                            all_significance[var][lag][maxlag] = None
        except Exception as e:
            print(f"    Error processing maxlag {maxlag}: {e}")
            continue
    
    return {'pvalues': all_pvalues, 'significance': all_significance}

def create_composite_heatmap_all_pvalues(data_dict, output_file):
    """Create composite heatmap showing best p-value for each variable-lag combination with proper color coding."""
    
    all_pvalues_dict = data_dict['pvalues']
    all_significance_dict = data_dict['significance']
    
    # Get all variables
    all_expected_vars = [
        'Market_Rate_3Month_diff', 'Market_Rate_6Month_diff',
        'Gilt_Price_Index_diff', 'Exchange_Rate_USD_diff',
        'Imports_diff', 'Exports_diff',
        'Wheat_Price_diff', 'Industrial_Share_Price_Index_diff',
        'Gold_Flow_diff', 'BoE_Reserve_Notes_Coin_diff',
    ]
    
    # Create matrices: rows = variables, columns = lags (1-6)
    matrix = np.full((len(all_expected_vars), 6), np.nan)
    significance_matrix = np.full((len(all_expected_vars), 6), None, dtype=object)  # Store significance level
    mask = np.zeros((len(all_expected_vars), 6), dtype=bool)  # True = grey out
    
    for i, var in enumerate(all_expected_vars):
        for lag in range(1, 7):
            if var in all_pvalues_dict and lag in all_pvalues_dict[var]:
                # Get best (minimum) p-value and its significance level across all maxlag specs
                best_pval = None
                best_sig = None
                best_priority = 999  # Lower = higher priority (Bonferroni=1, FDR=2, Uncorrected=3)
                
                for maxlag, pval in all_pvalues_dict[var][lag].items():
                    if not np.isnan(pval) and pval is not None:
                        sig = all_significance_dict.get(var, {}).get(lag, {}).get(maxlag, None)
                        priority = {'Bonferroni': 1, 'FDR': 2, 'Uncorrected': 3, None: 4}.get(sig, 4)
                        
                        if best_pval is None or pval < best_pval or (pval == best_pval and priority < best_priority):
                            best_pval = pval
                            best_sig = sig
                            best_priority = priority
                
                if best_pval is not None:
                    matrix[i, lag - 1] = best_pval
                    significance_matrix[i, lag - 1] = best_sig
                else:
                    # No valid p-values found - set to 1.0 (not significant) instead of masking
                    matrix[i, lag - 1] = 1.0
                    significance_matrix[i, lag - 1] = None
            else:
                # This lag was never tested - set to 1.0 (not significant) instead of masking
                matrix[i, lag - 1] = 1.0
                significance_matrix[i, lag - 1] = None
    
    # Create DataFrame for easier plotting
    df = pd.DataFrame(matrix, 
                     index=[v.replace('_diff', '') for v in all_expected_vars],
                     columns=[f'Lag {i+1}' for i in range(6)])
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 11))
    
    # Create custom colormap based on actual significance levels (not just p-value thresholds)
    from matplotlib.colors import ListedColormap
    import matplotlib.patches as mpatches
    
    # Create a matrix of colors based on significance level
    color_matrix = np.full((len(all_expected_vars), 6), '#FFA500', dtype=object)  # Default: orange (not significant)
    
    for i, var in enumerate(all_expected_vars):
        for lag in range(6):
            if not mask[i, lag]:
                sig = significance_matrix[i, lag]
                if sig == 'Bonferroni':
                    color_matrix[i, lag] = '#8B4513'  # Brown
                elif sig == 'FDR':
                    color_matrix[i, lag] = '#FF6347'  # Tomato/coral
                elif sig == 'Uncorrected':
                    color_matrix[i, lag] = 'red'
                else:
                    color_matrix[i, lag] = '#FFA500'  # Orange (not significant)
    
    # Create heatmap with custom colors - manually draw colored rectangles
    plot_data = df.copy()
    plot_data = plot_data.clip(lower=1e-6, upper=1.0)
    
    # Draw colored rectangles for each cell - show all 60 cells (no grey, no masking)
    for i in range(len(all_expected_vars)):
        for j in range(6):
            rect = mpatches.Rectangle((j-0.5, i-0.5), 1, 1, 
                                     facecolor=color_matrix[i, j], 
                                     edgecolor='gray', linewidth=0.5)
            ax.add_patch(rect)
            # Add text annotation - enlarged for manuscript readability
            pval = plot_data.iloc[i, j]
            if not np.isnan(pval) and pval < 1.0:  # Only show p-values that aren't placeholder 1.0
                ax.text(j, i, f'{pval:.4f}', ha='center', va='center', 
                       fontsize=14, color='black', weight='bold')
    
    # Set ticks and labels
    ax.set_xticks(range(6))
    ax.set_xticklabels([f'Lag {i+1}' for i in range(6)])
    ax.set_yticks(range(len(all_expected_vars)))
    ax.set_yticklabels([v.replace('_diff', '') for v in all_expected_vars])
    ax.tick_params(axis='x', labelsize=13)
    ax.tick_params(axis='y', labelsize=13)
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(len(all_expected_vars)-0.5, -0.5)
    
    # Customize
    ax.set_title('Best P-Values Across All Maxlag Specifications\n(Composite of Maxlag 1-6 Models)',
                fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Lag', fontsize=14, fontweight='bold')
    ax.set_ylabel('Predictor Variable', fontsize=14, fontweight='bold')
    
    # Create simple legend with patches instead of colorbar (more reliable)
    from matplotlib.patches import Patch
    
    legend_elements = [
        Patch(facecolor='#8B4513', alpha=0.7, label='Bonferroni significant'),
        Patch(facecolor='#FF6347', alpha=0.7, label='FDR significant'),
        Patch(facecolor='red', alpha=0.7, label='Uncorrected significant'),
        Patch(facecolor='#FFA500', alpha=0.7, label='Not significant')
    ]
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=10)
    
    plt.tight_layout()
    
    # Save
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_file, dpi=300, bbox_inches='tight', format='pdf')
    plt.close(fig)
    
    print(f"\nComposite heatmap saved to {output_file}")
    
    # Print summary
    print(f"\nSummary:")
    print(f"Total variables: {len(all_expected_vars)}")
    print(f"Total cells: {len(all_expected_vars) * 6}")
    print(f"Cells with actual p-values: {np.sum(~np.isnan(matrix) & (matrix < 1.0))}")
    print(f"Cells with significance: {np.sum(significance_matrix != None)}")
    print(f"  - Bonferroni: {np.sum(significance_matrix == 'Bonferroni')}")
    print(f"  - FDR: {np.sum(significance_matrix == 'FDR')}")
    print(f"  - Uncorrected: {np.sum(significance_matrix == 'Uncorrected')}")
    print(f"  - Not significant: {np.sum(significance_matrix == None)}")

if __name__ == "__main__":
    print("Extracting all p-values and significance from Granger causality models...")
    print("This may take a few minutes as it re-runs the analysis for each maxlag...")
    
    data_dict = extract_all_pvalues_from_models('Bank_Rate_diff', maxlags=[1,2,3,4,5,6])
    
    output_file = Path("../results/granger_causality_results/Bank_Rate_diff/composite_pvalues_heatmap.pdf")
    create_composite_heatmap_all_pvalues(data_dict, output_file)

