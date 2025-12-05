import glob
import json
import pandas as pd
import numpy as np
import zlib
from pathlib import Path

# --- PATH CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# Definitive Path
DEFINITIVE_PATH = PROJECT_ROOT / "experiments" / "exec" / "final_runs"
# Preliminary Path
PRELIMINARY_PATH = Path("/home/colossus/LLM/MDPI-EVOLMD/experiments archives/exp_memoria/exec_preliminar")

# --- TEXT MAPPING ---
TEXT_MAPPING = {
    "brother just look italy": "Texto 1",
    "this quarantine has kicked": "Texto 2",
    "update our action center": "Texto 3"
}

def identify_text(ref_content):
    content_lower = ref_content.lower()
    for snippet, name in TEXT_MAPPING.items():
        if snippet in content_lower:
            return name
    return "Unknown Text"

# --- METRIC FUNCTIONS ---

def calculate_compression_ratio(text: str) -> float:
    """
    Calculates the Compression Ratio of a text.
    """
    if not text:
        return 1.0  # An empty text has no redundancy

    try:
        original_size = len(text.encode('utf-8'))
        if original_size == 0:
            return 1.0
            
        compressed_size = len(zlib.compress(text.encode('utf-8')))
        if compressed_size == 0:
            return 1.0 # Avoid division by zero
            
        return original_size / compressed_size
        
    except Exception:
        return 1.0 # Safe fallback

def calculate_internal_repetition(
    text: str,
    n_min: int = 2,
    n_max: int = 3
) -> float:
    """
    Measures Internal Self-Repetition.
    Matched exactly to metrics/diversity.py: Checks n-grams range [2, 3].
    """
    if not text: return 0.0
    
    all_ngrams = []
    words = text.lower().split()
    
    # Generate all n-grams in the [n_min, n_max] range
    for n in range(n_min, n_max + 1):
        if len(words) < n:
            continue # Skip if text is shorter than n
        for i in range(len(words) - n + 1):
            all_ngrams.append(" ".join(words[i:i+n]))
            
    if not all_ngrams:
        return 0.0  # 0% repetition if no n-grams were found
        
    total_ngrams = len(all_ngrams)
    unique_ngrams = len(set(all_ngrams))
    
    # This is the rate of n-grams that are repetitions.
    repetition_rate = (total_ngrams - unique_ngrams) / float(total_ngrams)
    return repetition_rate

# --- PROCESSING LOGIC ---

def process_implementation(base_path, impl_name, file_start, file_end):
    data_rows = []
    
    # We search for the "End" files to identify valid runs, then look for "Start" in same folder
    search_pattern = str(base_path / "**" / file_end)
    files = glob.glob(search_pattern, recursive=True)
    
    print(f"--- Processing {impl_name}: {len(files)} runs found ---")
    
    for file_path_end in files:
        try:
            path_end = Path(file_path_end)
            dir_obj = path_end.parent
            
            # 1. Identify Reference
            ref_path = dir_obj / "reference.txt"
            if not ref_path.exists(): ref_path = dir_obj / "reference_text.txt"
            if not ref_path.exists(): continue
            
            ref_text = ref_path.read_text(encoding="utf-8").strip()
            text_id = identify_text(ref_text)
            
            # 2. Define path for Start file
            path_start = dir_obj / file_start
            
            # 3. Process Stages (Start and End)
            stages = [("Start", path_start), ("End", path_end)]
            
            for stage_name, json_path in stages:
                if not json_path.exists():
                    continue
                    
                with open(json_path, 'r', encoding='utf-8') as f:
                    population = json.load(f)
                
                # Extract texts
                texts = [ind.get('generated_data', '') for ind in population]
                texts = [t for t in texts if t and t.strip()]
                
                if not texts: continue
                
                # Calculate Metrics per Individual
                lcr_scores = [calculate_compression_ratio(t) for t in texts]
                isr_scores = [calculate_internal_repetition(t) for t in texts]
                
                # Average for the population
                avg_lcr = np.mean(lcr_scores)
                avg_isr = np.mean(isr_scores)
                
                data_rows.append({
                    "Implementation": impl_name,
                    "Text_ID": text_id,
                    "Stage": stage_name, # Start or End
                    "Avg_LCR": avg_lcr,
                    "Avg_ISR": avg_isr
                })
            
            print(f"   > {text_id} ({dir_obj.name[-5:]}) processed.")
            
        except Exception as e:
            print(f"Error in {dir_obj.name}: {e}")
            
    return data_rows

# --- MAIN ---

def main():
    print(">>> Starting Internal Quality Analysis (LCR & ISR)...")
    
    # 1. Process Definitive (MESAP)
    # Start: population_gen_0.json, End: population_final.json
    res_def = process_implementation(
        DEFINITIVE_PATH, "Definitive", 
        "population_gen_0.json", "population_final.json"
    )
    
    # 2. Process Preliminary (MDPI)
    # Start: data_inicial_evaluada.json, End: data_final_evaluada.json
    res_prelim = process_implementation(
        PRELIMINARY_PATH, "Preliminary", 
        "data_inicial_evaluada.json", "data_final_evaluada.json"
    )
    
    all_results = res_def + res_prelim
    df = pd.DataFrame(all_results)
    
    if df.empty:
        print("No data.")
        return

    # 3. Summary Table
    # Group by Implementation, Text, and Stage
    summary = df.groupby(["Text_ID", "Implementation", "Stage"]).agg({
        "Avg_LCR": "mean",
        "Avg_ISR": "mean"
    }).reset_index()
    
    # Sort for easier reading: Text -> Implementation -> Start/End
    summary = summary.sort_values(by=["Text_ID", "Implementation", "Stage"], ascending=[True, True, False])
    
    summary.to_csv("internal_quality_table.csv", index=False)
    
    print("\n" + "="*50)
    print("✅ Analysis Complete. Saved to 'internal_quality_table.csv'")
    print("="*50)
    print(summary)

if __name__ == "__main__":
    main()