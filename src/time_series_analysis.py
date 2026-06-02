"""
Time Series Visualization for Granger Causality Analysis

This module generates dual-axis time series plots comparing lagged search term
volumes against ILI rates for significant Granger-causal relationships.

For each significant search term identified by the Granger causality pipeline,
this script creates publication-quality visualizations showing:
- Primary axis: ILI rate time series
- Secondary axis: Lagged search term volume
- Highlighted significant lag periods

Author: Xi Chen
Date: September 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import numpy as np
import os
from datetime import datetime
import re
from confs import *

def parse_state_summary(filepath):
    """Parse the response variable significant terms summary file"""
    significant_combinations = []
    
    # Check if it's a CSV file or TXT file
    if filepath.endswith('.csv'):
        # Parse CSV format
        try:
            import pandas as pd
            df = pd.read_csv(filepath)
            
            for _, row in df.iterrows():
                significant_combinations.append({
                    'term': row['Term'],
                    'state': response_var,  # Use current response_var from config
                    'maxlag': int(row['Lag']),  # Lag is now just the number
                    'p_value': row['P_Value'],
                    'significance_type': row['Significance']
                })
        except Exception as e:
            print(f"Error reading CSV file {filepath}: {e}")
            return []
    else:
        # Parse TXT format (legacy support)
        with open(filepath, 'r') as f:
            lines = f.readlines()
        
        current_term = None
        for i, line in enumerate(lines):
            line_original = line
            line = line.strip()
            
            # Check for the format: "term significant combinations:"
            if ' significant combinations:' in line:
                current_term = line.split(' significant combinations:')[0].strip()
            elif line and current_term and line_original.startswith('  ') and not line.startswith('===') and not line.startswith('Total') and not line.startswith('Unique') and not line.startswith('States') and not line.startswith('Direction'):
                # Parse: "  Bank_Rate_diff_maxlag4_lag4: p=0.001234 (Bonferroni)" or "  {response_var}_lag3: p=0.001234 (Bonferroni)"
                if ':' in line and 'p=' in line:
                    # Extract response variable and lag
                    response_var_lag_part = line.split(':')[0]
                    # Try to match maxlag_lag format first: Bank_Rate_diff_maxlag4_lag4
                    maxlag_lag_match = re.search(r'(\w+)_maxlag\d+_lag(\d+)', response_var_lag_part)
                    if maxlag_lag_match:
                        response_var_name = maxlag_lag_match.group(1)
                        maxlag = int(maxlag_lag_match.group(2))
                    else:
                        # Fall back to simple _lag format: Bank_Rate_diff_lag3
                        response_var_lag_match = re.search(r'(\w+)_lag(\d+)', response_var_lag_part)
                        if response_var_lag_match:
                            response_var_name = response_var_lag_match.group(1)
                            maxlag = int(response_var_lag_match.group(2))
                        else:
                            continue
                    
                    # Extract p-value and significance type
                    p_value_match = re.search(r'p=([\d.]+)', line)
                    significance_match = re.search(r'\(([^)]+)\)', line)
                    
                    if p_value_match and significance_match:
                        p_value = float(p_value_match.group(1))
                        significance_type = significance_match.group(1)
                        
                        significant_combinations.append({
                            'term': current_term,
                            'state': response_var_name,
                            'maxlag': maxlag,
                            'p_value': p_value,
                            'significance_type': significance_type
                        })
                    else:
                        pass  # Skip lines that don't parse correctly
                else:
                    pass  # Skip lines that don't contain required elements
    
    return significant_combinations

def load_state_data(response_var_name, start_year=None, end_year=None):
    """Load response variable data with optional date filtering"""
    state_file = os.path.join(data_dir, file_name)
    
    if not os.path.exists(state_file):
        print(f"Warning: State file {state_file} not found")
        return None
    
    # Load state data
    df_state = pd.read_csv(state_file)
    
    # --- FIX: Create Decimal_Date for smooth pre-1900 plotting ---
    # This prevents the "jagged trapezoid" issue by creating a continuous float time axis
    if 'Year' in df_state.columns and 'Month' in df_state.columns:
        df_state = df_state.sort_values(['Year', 'Month']).reset_index(drop=True)
        df_state['Decimal_Date'] = df_state['Year'] + (df_state['Month'] - 1) / 12
    # -----------------------------------------------------------
    
    # Parse date/Year - support both formats
    if 'Year' in df_state.columns:
        # Annual data with Year column
        if 'Decimal_Date' not in df_state.columns:
             df_state = df_state.sort_values('Year').reset_index(drop=True)
        
        # Try to create a standard date object, but catch errors for pre-1900
        try:
            df_state['date'] = pd.to_datetime(df_state['Year'].astype(str) + '-01-01')
        except:
            # If datetime fails (pre-1900), we just rely on Year/Decimal_Date
            pass
            
        df_state['YEAR'] = df_state['Year']
    elif 'Date' in df_state.columns:
        # Monthly/weekly data with Date column (capital D)
        df_state['date'] = pd.to_datetime(df_state['Date'], errors='coerce')
        df_state['YEAR'] = df_state['date'].dt.year
    elif 'date' in df_state.columns:
        # Weekly/monthly data with date column (lowercase)
        df_state['date'] = pd.to_datetime(df_state['date'], errors='coerce')
        df_state['YEAR'] = df_state['date'].dt.year
    else:
        # No date column - assume sequential data
        df_state['date'] = pd.date_range(start='1700-01-01', periods=len(df_state), freq='YS')
        df_state['YEAR'] = df_state['date'].dt.year
    
    # Filter by date range if specified
    if start_year is not None:
        df_state = df_state[df_state['YEAR'] >= start_year]
    if end_year is not None:
        df_state = df_state[df_state['YEAR'] <= end_year]
    
    # Sort by date (or Decimal_Date if date is missing/NaT)
    if 'Decimal_Date' in df_state.columns:
        df_state = df_state.sort_values('Decimal_Date').reset_index(drop=True)
    elif 'date' in df_state.columns:
        df_state = df_state.sort_values('date').reset_index(drop=True)
    
    return df_state

def create_state_analysis_plot(term, df_state, significant_info, output_dir, response_var_name):
    """Create response variable analysis plot for a single term"""
    
    # Calculate title info FIRST to determine spacing needs
    num_title_lines = 1
    title_fontsize = 10
    if significant_info:
        title_parts = []
        for s in significant_info:
            title_parts.append(f"maxlag {s['maxlag']}, p={s['p_value']:.6f} ({s['significance_type']})")
        title_info = ', '.join(title_parts)
        base_title = f'{term} → {response_var} Activity (Significant: {title_info})'
        
        # Only wrap if title is too long (approximately 100 characters for 18-inch figure)
        from textwrap import wrap
        if len(base_title) > 100:
            # Wrap at approximately 100 characters to fit within subplot width
            wrapped_title = '\n'.join(wrap(base_title, width=100))
            title_fontsize = 9
            num_title_lines = wrapped_title.count('\n') + 1
        else:
            wrapped_title = base_title
            title_fontsize = 10
            num_title_lines = 1
    else:
        wrapped_title = f'{term} → {response_var} Activity'
        title_fontsize = 12
        num_title_lines = 1
    
    # Handle single subplot case
    if max_lags_to_test == 1:
        fig, ax = plt.subplots(1, 1, figsize=(15, 4))
        axes = [ax] 
    elif max_lags_to_test >= 6:
        # 2-column layout: lags 1-3 in column 1, lags 4-6 in column 2
        fig, axes = plt.subplots(3, 2, figsize=(20, 14))
        axes = axes.flatten()
        # Only use first 6 axes
        axes = axes[:6]
    else:
        fig, axes = plt.subplots(max_lags_to_test, 1, figsize=(15, 4 * max_lags_to_test))
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes] if not isinstance(axes, np.ndarray) else axes
    
    # Automatically calculate top margin based on title height to prevent overlap
    if max_lags_to_test >= 6:
        # Calculate space needed for title automatically
        # Estimate: each line of title needs ~0.10 of figure height (more accurate)
        # Add extra padding (0.15) to ensure no overlap
        title_height_estimate = num_title_lines * 0.10 + 0.15  # Space per line + padding
        # Top margin = 1.0 - title_height_estimate, allow more space for long titles
        top_margin = max(0.50, 1.0 - title_height_estimate)  # Lower minimum to allow more title space
        plt.subplots_adjust(left=0.08, right=0.95, top=top_margin, bottom=0.08, wspace=0.4, hspace=0.5)
    elif max_lags_to_test > 1:
        # For 2-5 lags, also account for title
        title_height_estimate = num_title_lines * 0.08 + 0.15
        top_margin = max(0.70, 1.0 - title_height_estimate)  # Lower minimum to allow more title space
        plt.subplots_adjust(left=0.1, right=0.95, top=top_margin, bottom=0.08, hspace=0.4)
    
    # --- FIX: Determine X-Axis Column ---
    if 'Decimal_Date' in df_state.columns:
        x_col = 'Decimal_Date'
        use_numeric_axis = True
    else:
        x_col = 'date'
        use_numeric_axis = False
    # ------------------------------------

    # Detect data frequency
    freq = 'annual'
    time_unit = 'year(s)'
    
    if use_numeric_axis:
        # Calculate diffs on the decimal date
        date_diff = df_state[x_col].diff().dropna()
        if len(date_diff) > 0:
            median_diff = date_diff.median()
            if median_diff < 0.02: # Approx 1/52 (weekly)
                freq = 'weekly'
                time_unit = 'week(s)'
            elif median_diff < 0.09: # Approx 1/12 (monthly)
                freq = 'monthly'
                time_unit = 'month(s)'
    elif 'date' in df_state.columns:
        date_diff = df_state['date'].diff().dropna()
        if len(date_diff) > 0:
            median_diff = date_diff.median()
            if median_diff.days <= 7:
                freq = 'weekly'
                time_unit = 'week(s)'
            elif median_diff.days <= 35:
                freq = 'monthly'
                time_unit = 'month(s)'
    
    # Add title (already calculated above)
    # Position suptitle slightly below top to account for its height
    # For multi-line titles, position lower to prevent overlap
    # COMMENTED OUT - title removed to avoid overlap issues
    # suptitle_y = 0.98 if num_title_lines == 1 else 0.99 - (num_title_lines - 1) * 0.02
    # fig.suptitle(wrapped_title, fontsize=title_fontsize, fontweight='bold', 
    #             y=suptitle_y, x=0.5, ha='center', va='top')
    
    for lag in range(1, max_lags_to_test + 1):
        # For 2-column layout (3 rows x 2 cols):
        # Column 1: lags 1, 2, 3 → indices 0, 2, 4 (row 0,1,2 in col 0)
        # Column 2: lags 4, 5, 6 → indices 1, 3, 5 (row 0,1,2 in col 1)
        # Flattened: [0,1, 2,3, 4,5] = [row0col0, row0col1, row1col0, row1col1, row2col0, row2col1]
        if max_lags_to_test >= 6:
            if lag <= 3:
                # Column 1: row = lag - 1, col = 0
                ax_idx = (lag - 1) * 2  # Lag 1→0, Lag 2→2, Lag 3→4
            else:
                # Column 2: row = lag - 4, col = 1
                ax_idx = (lag - 4) * 2 + 1  # Lag 4→1, Lag 5→3, Lag 6→5
        else:
            ax_idx = lag - 1
        
        if ax_idx >= len(axes):
            continue
            
        ax = axes[ax_idx]
        
        # Create lagged term data
        df_state[f'{term}_lag{lag}'] = df_state[term].shift(lag)
        
        is_significant = any(s['maxlag'] == lag for s in significant_info)
        
        # Get data for plotting
        plot_data = df_state[[x_col, f'{term}_lag{lag}']].copy()
        plot_data = plot_data.dropna(subset=[f'{term}_lag{lag}'])
        
        # Plot lagged search term (X variable)
        # --- FIX: Using x_col instead of hardcoded 'date' ---
        if is_significant:
            ax.plot(plot_data[x_col], plot_data[f'{term}_lag{lag}'], 
                   label=f'{term} ({lag} {time_unit} ago)', color='red', alpha=0.8, linewidth=1.5, 
                   linestyle='-', antialiased=True)
        else:
            ax.plot(plot_data[x_col], plot_data[f'{term}_lag{lag}'], 
                   label=f'{term} ({lag} {time_unit} ago)', color='blue', alpha=0.7, linewidth=1.5, 
                   linestyle='-', antialiased=True)
        
        # Create dual y-axis for response variable (Y variable)
        ax_twin = ax.twinx()
        
        response_data = df_state[[x_col, response_var]].copy()
        response_data = response_data.dropna(subset=[response_var])
        
        # --- FIX: Using x_col instead of hardcoded 'date' ---
        ax_twin.plot(response_data[x_col], response_data[response_var], 
                    label=f'{response_var} Activity (current)', color='green', alpha=0.8, linewidth=1.5,
                    linestyle='-', antialiased=True)
        
        # Customize plot - shorter title to prevent overlap
        ax.set_title(f'Lag {lag}: {term} ({lag} {time_unit} ago) → {response_var}', fontweight='bold', fontsize=12, pad=10)
        ax.set_ylabel(f'{term} (X variable)', color='blue', labelpad=15)
        ax_twin.set_ylabel(f'{response_var} (Y variable)', color='green', labelpad=15)
        ax.grid(True, alpha=0.3)
        
        # Adjust tick label padding to prevent overlap
        ax.tick_params(axis='y', pad=5)
        ax_twin.tick_params(axis='y', pad=5)
        
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax_twin.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        # --- FIX: Custom Axis Formatting ---
        if use_numeric_axis:
            # Simple numeric formatter for float years (1870.5)
            ax.set_xlabel("Year")
            ax.xaxis.get_major_formatter().set_useOffset(False)
        else:
            # Original Date Formatting for modern datetime objects
            x = df_state['date']
            if freq == 'monthly':
                if len(x) > 200:
                    ax.xaxis.set_major_locator(mdates.YearLocator(5))
                elif len(x) > 100:
                    ax.xaxis.set_major_locator(mdates.YearLocator(2))
                else:
                    ax.xaxis.set_major_locator(mdates.YearLocator(1))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
            elif freq == 'weekly':
                ax.xaxis.set_major_locator(mdates.YearLocator(1))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
            else:
                if len(x) > 50:
                    ax.xaxis.set_major_locator(mdates.YearLocator(10))
                else:
                    ax.xaxis.set_major_locator(mdates.YearLocator(5))
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    # Adjust layout with more padding to prevent y-axis label overlap and title overlap
    # Spacing is already set above with subplots_adjust for multi-subplot figures
    # Only use tight_layout for single subplot - DO NOT call for multi-subplot as it overrides subplots_adjust
    if max_lags_to_test == 1:
        plt.tight_layout(rect=[0.05, 0, 0.95, 0.96], pad=2.0)
    # For multi-subplot, ensure spacing is maintained (already set above, but re-apply to be safe)
    elif max_lags_to_test >= 6:
        plt.subplots_adjust(left=0.08, right=0.95, top=0.94, bottom=0.08, wspace=0.4, hspace=0.5)
    elif max_lags_to_test > 1:
        plt.subplots_adjust(left=0.1, right=0.95, top=0.94, bottom=0.08, hspace=0.4)
    
    clean_term = term.replace('/', '_').replace(' ', '_').replace('(', '').replace(')', '')
    # Save as PDF with simplified name for LaTeX (just the variable name)
    filename = os.path.join(output_dir, f"{clean_term}.pdf")
    plt.savefig(filename, format='pdf', bbox_inches='tight')
    plt.close()

def create_term_plots(term, significant_combinations, output_dir):
    """Create analysis plots for a single term for the response variable"""
    
    # Filter significant combinations for this term
    term_significant = [s for s in significant_combinations if s['term'] == term]
    
    # Even if no significant combinations, still create plots to visualize the relationship
    if not term_significant:
        print(f"No significant combinations found for term: {term} - creating visualization anyway")
    
    # Create plots for the response variable
    # Load data
    df_state = load_state_data(response_var)
    if df_state is None:
        return
    
    # Check if term exists in the data
    if term not in df_state.columns:
        print(f"    Warning: Term '{term}' not found in {response_var} dataset")
        return
    
    # Get significant info for this response variable
    response_var_significant = [s for s in term_significant if s['state'] == response_var]
    
    # Create analysis plot directly in output_dir (no subfolder)
    create_state_analysis_plot(term, df_state, response_var_significant, output_dir, response_var)

def main(start_year=None, end_year=None):
    """Main function to generate all time series plots with optional date range filtering"""
    print("Loading significant terms...")
    
    # Parse significant terms using configuration - look in granger causality subfolder
    granger_results_dir = os.path.join(result_dir, granger_causality_prefix, response_var)
    
    # Try to find CSV files first, then fall back to TXT files
    csv_files = []
    for lag in range(1, max_lags_to_test + 1):
        csv_file = os.path.join(granger_results_dir, f"{results_prefix}_{response_var}_lag{lag}.csv")
        if os.path.exists(csv_file):
            csv_files.append(csv_file)
    
    if not csv_files:
        # Fall back to summary file
        summary_file = os.path.join(granger_results_dir, f"{summary_prefix}_{response_var}.txt")
        if not os.path.exists(summary_file):
            print(f"No CSV files or summary file found in: {granger_results_dir}")
            print("Please run granger_causality_pipeline_refactored.py first")
            return
        summary_files = [summary_file]
    else:
        summary_files = csv_files
    
    # Parse all files (CSV or TXT)
    significant_combinations = []
    for file_path in summary_files:
        file_combinations = parse_state_summary(file_path)
        significant_combinations.extend(file_combinations)
    
    print(f"Found {len(significant_combinations)} significant combinations")
    
    # Get unique terms from significant combinations
    unique_terms_from_results = list(set([s['term'] for s in significant_combinations]))
    print(f"Unique significant terms from analysis: {unique_terms_from_results}")
    
    # Get unique response variables
    unique_response_vars = list(set([s['state'] for s in significant_combinations]))
    print(f"Response variables analyzed: {unique_response_vars}")
    
    print("Loading data...")
    
    # Create output directory based on date range - use granger causality subfolder
    if start_year is not None or end_year is not None:
        # Create date-specific folder name
        start_str = str(start_year) if start_year is not None else "start"
        end_str = str(end_year) if end_year is not None else "end"
        output_dir = os.path.join(result_dir, granger_causality_prefix, response_var, time_series_prefix, f"_{start_str}-{end_str}_")
        print(f"Filtering data from year {start_year} to {end_year}")
    else:
        output_dir = os.path.join(result_dir, granger_causality_prefix, response_var, time_series_prefix)
        print("No date range specified - using full dataset")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # ALWAYS get all predictor variables from the data file to create plots for all variables
    # This ensures we plot all variables, not just the significant ones
    df_state = load_state_data(response_var)
    if df_state is not None:
        # Get all columns except Year, Date, date, Month, and response variable
        all_predictors = [col for col in df_state.columns if col not in ['Year', 'Date', 'date', 'Month', 'YEAR', 'MONTH', 'WEEK', response_var, 'Decimal_Date']]
        unique_terms = all_predictors
        print(f"Creating plots for all {len(unique_terms)} predictor variables: {unique_terms}")
        
        # Show which ones were significant
        if unique_terms_from_results:
            significant_set = set(unique_terms_from_results)
            non_significant = [t for t in unique_terms if t not in significant_set]
            print(f"  - {len(unique_terms_from_results)} variables with significant results: {unique_terms_from_results}")
            if non_significant:
                print(f"  - {len(non_significant)} variables without significant results (will still be plotted): {non_significant}")
    else:
        print("Could not load data file. Cannot create plots.")
        return
    
    # Generate plots for each term
    for i, term in enumerate(unique_terms, 1):
        try:
            create_term_plots(term, significant_combinations, output_dir)
        except Exception as e:
            print(f"Error processing term '{term}': {e}")
            import traceback
            traceback.print_exc()
    
    print(f"All plots saved to: {output_dir}")
    print(f"Total terms processed: {len(unique_terms)}")

if __name__ == "__main__":
    main()