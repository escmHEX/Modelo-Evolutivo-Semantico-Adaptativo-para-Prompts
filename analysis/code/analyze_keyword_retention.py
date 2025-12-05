import glob
import json
import pandas as pd
import nltk
from pathlib import Path
from rake_nltk import Rake

# --- SETUP NLTK ---
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# --- PATH CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

DEFINITIVE_PATH = PROJECT_ROOT / "experiments" / "exec" / "final_runs"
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

def identify_text(ref_content):
    content_lower = ref_content.lower()
    for snippet, name in TEXT_MAPPING.items():
        if snippet in content_lower:
            return name
    return "Unknown Text"

# --- METRIC FUNCTION ---

def calculate_rake_recall(reference_text, generated_texts):
    """
    1. Extracts key phrases from the Reference Text using RAKE.
    2. Checks what % of generated texts contain at least ONE of those keys.
    """
    # Initialize RAKE with English stopwords
    r = Rake()
    
    # Extract keywords from Reference
    r.extract_keywords_from_text(reference_text)
    # Get the top ranked phrases (e.g., 'corona virus', 'medical facility')
    # We take the top 50% to capture the main essence without noise
    all_keywords = r.get_ranked_phrases()
    if not all_keywords: return 0.0, []
    
    # Filter: Keep keywords longer than 3 chars to avoid noise
    ref_keywords = [k for k in all_keywords if len(k) > 3]
    
    hits = 0
    total = len(generated_texts)
    
    if total == 0: return 0.0, ref_keywords

    for text in generated_texts:
        text_lower = text.lower()
        # Check strict substring match
        if any(kw in text_lower for kw in ref_keywords):
            hits += 1
            
    return (hits / total), ref_keywords

# --- PROCESSING LOGIC ---

def process_folder(base_path, impl_name, json_filename):
    data_rows = []
    
    if not base_path.exists():
        print(f"⚠️ Path not found: {base_path}")
        return []

    search_pattern = str(base_path / "**" / json_filename)
    files = glob.glob(search_pattern, recursive=True)
    
    print(f"--- Processing {impl_name}: {len(files)} files ---")
    
    for file_path in files:
        try:
            path_obj = Path(file_path)
            dir_obj = path_obj.parent
            
            # Load Reference
            ref_path = dir_obj / "reference.txt"
            if not ref_path.exists(): ref_path = dir_obj / "reference_text.txt"
            if not ref_path.exists(): continue
            
            ref_text = ref_path.read_text(encoding="utf-8").strip()
            text_id = identify_text(ref_text)
            
            # Load Population
            with open(file_path, 'r', encoding='utf-8') as f:
                population = json.load(f)
            
            texts = [ind.get('generated_data', '') for ind in population]
            texts = [t for t in texts if t]
            
            if not texts: continue

            # Calculate RAKE Retention
            recall_score, extracted_keys = calculate_rake_recall(ref_text, texts)
            
            # Keep just the top 3 keywords for display/debug
            top_keys_str = ", ".join(extracted_keys[:3])
            
            data_rows.append({
                "Implementation": impl_name,
                "Text_ID": text_id,
                "RAKE_Retention": recall_score,
                "Ref_Keywords_Sample": top_keys_str
            })
            
            print(f"   > {text_id}: Retention={recall_score:.1%} (Keys: {top_keys_str}...)")
            
        except Exception as e:
            print(f"Error in {file_path}: {e}")
            
    return data_rows

# --- MAIN ---

def main():
    print(">>> Starting Keyword Retention Analysis (RAKE)...")
    
    res_prelim = process_folder(PRELIMINARY_PATH, "Preliminary", JSON_FILE_PRELIM)
    res_def = process_folder(DEFINITIVE_PATH, "Definitive", JSON_FILE_DEF)
    
    df = pd.DataFrame(res_prelim + res_def)
    
    if df.empty:
        print("No data.")
        return

    # Summary Table
    summary = df.groupby(["Text_ID", "Implementation"]).agg({
        "RAKE_Retention": "mean",
        "Ref_Keywords_Sample": "first" # Just to see what keys were used
    }).reset_index()
    
    summary.to_csv("keyword_retention_table.csv", index=False)
    
    print("\n" + "="*50)
    print("✅ Analysis Complete. Saved to 'keyword_retention_table.csv'")
    print("="*50)
    print(summary)

if __name__ == "__main__":
    main()