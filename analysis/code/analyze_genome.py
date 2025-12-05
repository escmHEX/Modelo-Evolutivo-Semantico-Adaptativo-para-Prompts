import glob
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter

# --- PATH CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# Definitive Path (MESAP)
DEFINITIVE_PATH = PROJECT_ROOT / "experiments" / "exec" / "final_runs"
# Preliminary Path (MDPI)
PRELIMINARY_PATH = Path("/home/colossus/LLM/MDPI-EVOLMD/experiments archives/exp_memoria/exec_preliminar")

# Filenames
JSON_FILE_PRELIM = "data_final_evaluada.json"
JSON_FILE_DEF = "population_final.json"

# --- TEXT MAPPING ---
TEXT_MAPPING = {
    "brother just look italy": "Texto 1",
    "this quarantine has kicked": "Texto 2",
    "update our action center": "Texto 3"
}

# --- VISUAL CONFIGURATION ---
COLOR_PALETTE = {
    "Preliminar": "#d62728",  # Rojo
    "Definitiva": "#1f77b4"   # Azul
}

# --- TRANSLATION MAPPING FOR CHARTS ---
# Ensures labels are grammatically correct in Spanish
LABEL_MAPPING = {
    "Role": "Roles",
    "Topic": "Tópicos"
}

def identify_text(ref_content):
    content_lower = ref_content.lower()
    for snippet, name in TEXT_MAPPING.items():
        if snippet in content_lower:
            return name
    return "Unknown Text"

def normalize_item(text):
    """Normalize text (lowercase and strip) to count unique items correctly."""
    if not text: return "unknown"
    return text.lower().strip()

# --- PROCESSING LOGIC ---

def process_implementation(base_path, impl_name, json_filename):
    all_items = []
    
    if not base_path.exists():
        print(f"⚠️ Warning: Path not found: {base_path}")
        return []

    search_pattern = str(base_path / "**" / json_filename)
    files = glob.glob(search_pattern, recursive=True)
    
    print(f"--- Processing {impl_name}: {len(files)} files found ---")
    
    for file_path in files:
        try:
            path_obj = Path(file_path)
            dir_obj = path_obj.parent
            
            # Load Reference
            ref_path = dir_obj / "reference.txt"
            if not ref_path.exists(): ref_path = dir_obj / "reference_text.txt"
            
            if not ref_path.exists():
                continue
                
            ref_text = ref_path.read_text(encoding="utf-8").strip()
            text_id = identify_text(ref_text)
            
            # Load Population
            with open(file_path, 'r', encoding='utf-8') as f:
                population = json.load(f)
            
            # Extract Roles and Topics
            roles = [normalize_item(ind.get('role', '')) for ind in population]
            topics = [normalize_item(ind.get('topic', '')) for ind in population]
            
            # Add to list for aggregation
            for r in roles:
                all_items.append({
                    "Implementation": impl_name,
                    "Text_ID": text_id,
                    "Type": "Role",
                    "Value": r
                })
            
            for t in topics:
                all_items.append({
                    "Implementation": impl_name,
                    "Text_ID": text_id,
                    "Type": "Topic",
                    "Value": t
                })
                
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            
    return all_items

def analyze_diversity(df):
    """
    Aggregates data to calculate richness statistics and Top-3 lists.
    """
    summary_rows = []
    
    # Group by Implementation, Text, and Type (Role/Topic)
    groups = df.groupby(["Implementation", "Text_ID", "Type"])
    
    for (impl, text_id, item_type), group_data in groups:
        values = group_data["Value"].tolist()
        
        # Metrics
        unique_count = len(set(values)) # Key metric for Richness
        
        # Top 3 Most Frequent
        counter = Counter(values)
        top_3 = counter.most_common(3)
        # Format as string: "role1 (count), role2 (count)..."
        top_3_str = ", ".join([f"{k} ({v})" for k, v in top_3])
        
        summary_rows.append({
            "Text_ID": text_id,
            "Attribute": item_type,
            "Implementation": impl,
            "Unique_Items": unique_count,
            "Top_3_Frequent": top_3_str
        })
        
    return pd.DataFrame(summary_rows)

def plot_counts(df, item_type, output_file):
    """Generates a bar chart comparing Unique Items with Correct Spanish Labels."""
    subset = df[df["Attribute"] == item_type]
    
    if subset.empty:
        return

    # Get the correct Spanish plural label
    label_text = LABEL_MAPPING.get(item_type, item_type + "s")

    plt.figure(figsize=(10, 6))
    sns.set_style("whitegrid")
    
    # Bar Plot
    sns.barplot(
        data=subset,
        x="Text_ID",
        y="Unique_Items",
        hue="Implementation",
        palette=COLOR_PALETTE
    )
    
    plt.title(f"Comparativa de {label_text}", fontsize=16)
    plt.xlabel("Texto de Referencia", fontsize=12)
    plt.ylabel(f"Cantidad de {label_text} Únicos", fontsize=12)
    plt.legend(title="Implementación")
    plt.tight_layout()
    
    plt.savefig(output_file, dpi=300)
    print(f"✅ Chart saved: {output_file}")
    plt.close()

# --- MAIN ---

def main():
    print(">>> Starting Genome Analysis (Roles & Topics)...")
    
    data_prelim = process_implementation(PRELIMINARY_PATH, "Preliminar", JSON_FILE_PRELIM)
    data_def = process_implementation(DEFINITIVE_PATH, "Definitiva", JSON_FILE_DEF)
    
    full_data = data_prelim + data_def
    
    if not full_data:
        print("No data found.")
        return
        
    df_raw = pd.DataFrame(full_data)
    
    # Analyze
    summary_df = analyze_diversity(df_raw)
    
    # Sort for clean reading
    summary_df = summary_df.sort_values(by=["Text_ID", "Attribute", "Implementation"])
    
    # Generate Charts
    plot_counts(summary_df, "Role", "chart_unique_roles.png")
    plot_counts(summary_df, "Topic", "chart_unique_topics.png")
    
    # Save CSV
    output_file = "genome_analysis_table.csv"
    # Remove Total_Items if it exists (it's not generated in analyze_diversity, but just in case)
    if "Total_Items" in summary_df.columns:
        summary_df = summary_df.drop(columns=["Total_Items"])

    summary_df.to_csv(output_file, index=False)
    
    print("\n" + "="*60)
    print(f"✅ Analysis Complete. Saved to: {output_file}")
    print("="*60)
    print(summary_df.to_string())

if __name__ == "__main__":
    main()