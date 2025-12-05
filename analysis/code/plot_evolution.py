import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# --- PATH CONFIGURATION ---

# 1. Determine the directory where this script is located (MESAP/analysis/code)
SCRIPT_DIR = Path(__file__).resolve().parent

# 2. Determine Project Root (MESAP/) by going up two levels
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# --- DEFINITIVE RESULTS PATH (Internal) ---
# Location: MESAP/experiments/exec/final_runs
DEFINITIVE_PATH = PROJECT_ROOT / "experiments" /  "exec" / "final_runs"

# --- PRELIMINARY RESULTS PATH (External) ---
# Location: Absolute path to the MDPI-EVOLMD folder
PRELIMINARY_PATH = Path("/home/colossus/LLM/MDPI-EVOLMD/experiments archives/exp_memoria/exec_preliminar")

# Validation check to ensure paths exist before running
if not DEFINITIVE_PATH.exists():
    print(f"⚠️ Warning: Definitive path not found at: {DEFINITIVE_PATH}")
if not PRELIMINARY_PATH.exists():
    print(f"⚠️ Warning: Preliminary path not found at: {PRELIMINARY_PATH}")

# --- VISUAL CONFIGURATION ---

# 1. Text Mapping: Content Snippet -> Readable Name
# Used to identify runs based on the reference text content found inside the folder.
TEXT_MAPPING = {
    "brother just look italy": "Texto 1",
    "this quarantine has kicked": "Texto 2",
    "update our action center": "Texto 3"
}

# 2. Fixed Order for Legends
ORDER_LIST = ["Texto 1", "Texto 2", "Texto 3"]

# 3. Fixed Colors (Consistent across both plots)
# Using standard distinct colors: Blue, Orange, Green
COLOR_PALETTE = {
    "Texto 1": "#1f77b4",       # Blue
    "Texto 2": "#ff7f0e",   # Orange
    "Texto 3": "#2ca02c"  # Green
}

# --- FUNCTION DEFINITIONS ---

def identify_text(ref_content):
    """
    Identifies which reference text was used based on content matching.
    Returns "Unknown Text" if no match is found.
    """
    content_lower = ref_content.lower()
    for snippet, name in TEXT_MAPPING.items():
        if snippet in content_lower:
            return name
    return "Texto Desconocido"

def load_metrics(base_path, impl_name, csv_filename, col_fitness):
    """
    Recursively loads and consolidates metric CSVs from all run folders.
    """
    all_data = []
    
    # Recursively find specific CSV files in all subdirectories
    search_pattern = str(Path(base_path) / "**" / csv_filename)
    files = glob.glob(search_pattern, recursive=True)
    
    print(f"--- Loading {impl_name}: {len(files)} runs found ---")
    
    for file_path in files:
        try:
            path_obj = Path(file_path)
            dir_obj = path_obj.parent
            
            # 1. Locate the Reference Text file
            # It handles naming conventions of both codes
            ref_path = dir_obj / "reference.txt"
            if not ref_path.exists(): 
                ref_path = dir_obj / "reference_text.txt"
            
            # Skip if we can't find the reference (can't identify the run)
            if not ref_path.exists():
                continue
                
            # Read reference content to identify the group
            ref_text = ref_path.read_text(encoding="utf-8").strip()
            text_name = identify_text(ref_text)
            
            # 2. Read the Metrics CSV
            df = pd.read_csv(file_path)
            
            # 3. Extract and Normalize Data
            # We explicitly select only generation and the target fitness column
            df_subset = df[['generation', col_fitness]].copy()
            
            # Rename fitness column to a standard 'fitness' for plotting
            df_subset.columns = ['generation', 'fitness']
            
            # Add metadata columns for grouping
            df_subset['Text_ID'] = text_name
            df_subset['Implementation'] = impl_name
            df_subset['Run_ID'] = dir_obj.name # Unique ID per run
            
            all_data.append(df_subset)
            
        except Exception as e:
            print(f"Error reading {file_path}: {e}")

    if not all_data:
        print(f"Warning: No data loaded for {impl_name}")
        return pd.DataFrame()
        
    return pd.concat(all_data, ignore_index=True)

def plot_evolution(df, impl_name, output_file):
    """
    Generates and saves the line plot for a specific implementation.
    """
    if df.empty:
        print(f"Skipping plot for {impl_name} (No data)")
        return

    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Plotting:
    # x: Generation
    # y: Fitness
    # hue_order=ORDER_LIST: Forces the legend to be Text 1, 2, 3.
    # ci=None: Disables the confidence interval shading (only shows the mean line)
    # palette=COLOR_PALETTE: Forces Text 1 to always be Blue, etc.}
    # markers=False: Removes the symbols, leaving clean lines.
    # style=None: Removes dashing variations.
    sns.lineplot(
        data=df, 
        x="generation", 
        y="fitness", 
        hue="Text_ID",
        hue_order=ORDER_LIST, 
        palette=COLOR_PALETTE,
        style=None,
        markers=False,
        dashes=False,
        linewidth=2.5,
        errorbar=None 
    )
    
    # Titles and Labels
    plt.title(f"Evolución del Fitness Promedio - {impl_name}", fontsize=16)
    plt.xlabel("Generaciones", fontsize=12)
    plt.ylabel("Fitness Promedio", fontsize=12)
    plt.legend(title="Texto de Referencia")
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=300)
    print(f"✅ Plot saved: {output_file}")
    plt.close()

# --- MAIN EXECUTION ---
def main():
    # 1. Load Preliminary Data
    # MDPI uses 'metrics_gen.csv' and the column is 'mean'
    print(">>> Loading PRELIMINARY Data...")
    df_prelim = load_metrics(PRELIMINARY_PATH, "Propuesta Preliminar", "metrics_gen.csv", "mean")
    
    # 2. Load Definitive Data
    # MESAP uses 'metrics_log.csv' and the column is 'mean_fitness'
    print(">>> Loading DEFINITIVE Data...")
    df_def = load_metrics(DEFINITIVE_PATH, "Propuesta Definitiva", "metrics_log.csv", "mean_fitness")
    
    # 3. Generate Plots
    plot_evolution(df_prelim, "Propuesta Preliminar", "grafico_evolucion_preliminar.png")
    plot_evolution(df_def, "Propuesta Definitiva", "grafico_evolucion_definitiva.png")

if __name__ == "__main__":
    main()