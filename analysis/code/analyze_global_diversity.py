import glob
import json
import zlib
import math
import pandas as pd
import numpy as np
from pathlib import Path
from collections import Counter
from nltk.util import ngrams
from nltk.tokenize import word_tokenize
import nltk

# NLTK Config
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# --- PATHS ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

DEFINITIVE_PATH = PROJECT_ROOT / "experiments" / "exec" / "final_runs"
PRELIMINARY_PATH = Path("/home/colossus/LLM/MDPI-EVOLMD/experiments archives/exp_memoria/exec_preliminar")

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
    return "Unknown_Text"

# --- METRICS IMPLEMENTATION (Paper Standard) ---

def calculate_global_compression_ratio(texts):
    """
    Global CR: Concatenates ALL texts into one corpus string and measures compression.
    CR = Uncompressed Size / Compressed Size
    Higher CR = More Redundancy (Lower Diversity).
    """
    if not texts: return 1.0
    # Concatenate all texts with a separator
    full_corpus = " ".join(texts)
    encoded = full_corpus.encode('utf-8')
    compressed = zlib.compress(encoded)
    
    if len(compressed) == 0: return 1.0
    return len(encoded) / len(compressed)

def calculate_srs_population(texts, n=4):
    """
    Calculates Standardized Repetition Score (SRS) based on the paper.
    Formula: SRS(d) = log(Sum(Count(ngrams in other docs)) + 1)
    We calculate SRS for each document and return the Mean Population SRS.
    """
    if len(texts) < 2: return 0.0
    
    # 1. Pre-tokenize and extract n-grams for all docs
    # Using 'set' for each doc because we check if n-gram appears in *other* docs (binary check per doc)
    doc_ngrams = []
    for t in texts:
        tokens = word_tokenize(t.lower())
        # Extract n-grams (size n)
        doc_ngs = list(ngrams(tokens, n))
        doc_ngrams.append(doc_ngs)
        
    # 2. Build a global counter to speed up lookups
    # "In how many docs does n-gram X appear?"
    global_ngram_counts = Counter()
    for ng_list in doc_ngrams:
        # Count unique n-grams per document to avoid double counting within same doc
        unique_ngs = set(ng_list) 
        global_ngram_counts.update(unique_ngs)
        
    # 3. Calculate SRS per document
    srs_scores = []
    for ng_list in doc_ngrams:
        total_repetitions = 0
        unique_ngs_in_doc = set(ng_list)
        
        for ng in unique_ngs_in_doc:
            # How many docs have this ngram?
            doc_count = global_ngram_counts[ng]
            # Subtract 1 because we don't count the document itself
            repeats_in_others = max(0, doc_count - 1)
            total_repetitions += repeats_in_others
            
        # Logarithmic scaling as per paper
        srs_val = math.log(total_repetitions + 1)
        srs_scores.append(srs_val)
        
    # Return mean SRS for the population
    return np.mean(srs_scores)

# --- PROCESSING ---

def process_folder(base_path, impl_name, json_filename):
    data_rows = []
    search_pattern = str(base_path / "**" / json_filename)
    files = glob.glob(search_pattern, recursive=True)
    
    print(f"--- Processing {impl_name}: {len(files)} runs ---")
    
    for file_path in files:
        try:
            path_obj = Path(file_path)
            dir_obj = path_obj.parent
            
            # Reference
            ref_path = dir_obj / "reference.txt"
            if not ref_path.exists(): ref_path = dir_obj / "reference_text.txt"
            if not ref_path.exists(): continue
            
            ref_text = ref_path.read_text(encoding="utf-8").strip()
            text_id = identify_text(ref_text)
            
            # Population
            with open(file_path, 'r', encoding='utf-8') as f:
                population = json.load(f)
            
            texts = [ind.get('generated_data', '') for ind in population if ind.get('generated_data')]
            if not texts: continue
            
            # --- CALCULATE METRICS ---
            # 1. CR (Global)
            cr_score = calculate_global_compression_ratio(texts)
            
            # 2. SRS (Standardized Repetition Score) - n=4
            srs_score = calculate_srs_population(texts, n=4)
            
            data_rows.append({
                "Implementation": impl_name,
                "Text_ID": text_id,
                "Global_CR": cr_score,
                "SRS_n4": srs_score
            })
            
            print(f"   > {text_id}: CR={cr_score:.2f}, SRS={srs_score:.2f}")
            
        except Exception as e:
            print(f"Error in {file_path}: {e}")
            
    return data_rows

def main():
    print(">>> Starting Global Diversity Analysis (CR & SRS)...")
    
    res_prelim = process_folder(PRELIMINARY_PATH, "Preliminary", JSON_FILE_PRELIM)
    res_def = process_folder(DEFINITIVE_PATH, "Definitive", JSON_FILE_DEF)
    
    df = pd.DataFrame(res_prelim + res_def)
    
    if df.empty:
        print("No data.")
        return

    # Summary
    summary = df.groupby(["Text_ID", "Implementation"]).agg({
        "Global_CR": "mean",
        "SRS_n4": "mean"
    }).reset_index()
    
    summary.to_csv("diversity_global_table.csv", index=False)
    
    print("\n" + "="*50)
    print("✅ Diversity Analysis Complete.")
    print("Saved to 'diversity_global_table.csv'")
    print("="*50)
    print(summary)

if __name__ == "__main__":
    main()