import glob
import json
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from bert_score import score as bert_score_func
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
import nltk

# --- SETUP NLTK ---
# Download NLTK data if missing
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

# --- PATH CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# Definitive: MESAP/experiments/exec/final_runs
DEFINITIVE_PATH = PROJECT_ROOT / "experiments" /  "exec" / "final_runs"
# Preliminary: Absolute Path
PRELIMINARY_PATH = Path("/home/colossus/LLM/MDPI-EVOLMD/experiments archives/exp_memoria/exec_preliminar")

# Input Filenames
JSON_FILE_PRELIM = "data_final_evaluada.json"
JSON_FILE_DEF = "population_final.json"

# --- TEXT MAPPING ---
TEXT_MAPPING = {
    "brother just look italy": "Texto 1",
    "this quarantine has kicked": "Texto 2",
    "update our action center": "Texto 3"
}

def identify_text(ref_content):
    """Identifies the reference text ID based on content."""
    content_lower = ref_content.lower()
    for snippet, name in TEXT_MAPPING.items():
        if snippet in content_lower:
            return name
    return "Unknown Text"

# --- METRIC FUNCTIONS ---

def clean_text(text):
    """
    Basic normalization:
    1. Remove leading/trailing whitespace.
    2. Remplace line breaks with spaces (avoids tokenization breaks).
    """
    if not text: return ""
    return text.replace('\n', ' ').strip()

def calculate_self_bleu(texts):
    """
    Calculates Self-BLEU (Diversity).
    Lower score = Higher Diversity.
    Higher score = Low Diversity (Mode Collapse).
    Optimizations:
    1. Uses nltk.word_tokenize instead of .split() for linguistic accuracy.
    2. Pre-tokenizes the entire list ONCE to avoid re-tokenizing inside the loop.
    """
    n = len(texts)
    if n < 2: return 0.0 

    # 1. Pre-tokenize all texts ONCE (Optimization)
    # Convert to lower case for diversity check to be case-insensitive (stricter)
    tokenized_population = [word_tokenize(t.lower()) for t in texts]

    scores = []
    chencherry = SmoothingFunction()
    
    # 2. Loop using pre-calculated tokens
    for i in range(n):
        candidate_tokens = tokenized_population[i]
        
        # References are all other sentences (slicing lists of tokens is fast)
        refs_tokens = tokenized_population[:i] + tokenized_population[i+1:]
        
        # BLEU-4 with smoothing
        score = sentence_bleu(refs_tokens, candidate_tokens, 
                              weights=(0.25, 0.25, 0.25, 0.25), 
                              smoothing_function=chencherry.method1)
        scores.append(score)
        
    return np.mean(scores)

def batch_calculate_bertscore(candidates, reference, model="bert-base-uncased"):
    """
    Calculates Raw BERTScore F1.
    We recalculate this for BOTH implementations to ensure a fair comparison
    using the exact same model instance and parameters.
    """
    refs = [reference] * len(candidates)
    if not candidates: return 0.0
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        # Calculate F1 score (index 2 of the return tuple P, R, F1)
        _, _, F1 = bert_score_func(candidates, refs, model_type=model, lang="en", verbose=False, device=device)
        return F1.mean().item()
    except Exception as e:
        print(f"Error calculating BERTScore: {e}")
        return 0.0

# --- PROCESSING LOGIC ---

def process_implementation(base_path, impl_name, json_filename):
    """Traverses folders and computes metrics for a specific implementation."""
    data_rows = []
    
    # Find all JSON files
    search_pattern = str(Path(base_path) / "**" / json_filename)
    files = glob.glob(search_pattern, recursive=True)
    
    print(f"--- Processing {impl_name}: {len(files)} files found ---")
    
    for file_path in files:
        try:
            path_obj = Path(file_path)
            dir_obj = path_obj.parent
            
            # 1. Load Reference
            ref_path = dir_obj / "reference.txt"
            if not ref_path.exists(): 
                ref_path = dir_obj / "reference_text.txt"
            
            if not ref_path.exists():
                continue
                
            ref_text = ref_path.read_text(encoding="utf-8").strip()
            text_id = identify_text(ref_text)
            
            # 2. Load Population Data
            with open(file_path, 'r', encoding='utf-8') as f:
                population = json.load(f)
            
            # Extract generated texts with better cleaning
            raw_texts = [ind.get('generated_data', '') for ind in population]
            texts = [clean_text(t) for t in raw_texts if t and t.strip()]
            
            if not texts:
                continue

            # 3. Calculate Metrics
            # Note: We recalculate BERTScore for EVERYONE to be fair.
            bert_raw = batch_calculate_bertscore(texts, ref_text)
            self_bleu = calculate_self_bleu(texts)
            
            # 4. Store Row
            data_rows.append({
                "Implementation": impl_name,
                "Text_ID": text_id,
                "BERTScore_Raw": bert_raw,
                "Self_BLEU": self_bleu
            })
            
            print(f"   > {text_id} ({dir_obj.name[-5:]}): BS={bert_raw:.3f}, SB={self_bleu:.3f}")
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            
    return data_rows

# --- MAIN ---

def main():
    print(">>> Starting Table Generation...")
    
    # 1. Process Data
    results_prelim = process_implementation(PRELIMINARY_PATH, "Preliminary", JSON_FILE_PRELIM)
    results_def = process_implementation(DEFINITIVE_PATH, "Definitive", JSON_FILE_DEF)
    
    all_results = results_prelim + results_def
    df = pd.DataFrame(all_results)
    
    if df.empty:
        print("No data extracted. Check paths.")
        return

    # 2. Group and Average
    # We group by Text and Implementation, calculating Mean
    summary_table = df.groupby(["Text_ID", "Implementation"]).agg({
        "BERTScore_Raw": "mean",
        "Self_BLEU": "mean"
    }).reset_index()
    
    # 3. Save to CSV
    output_file = "comparison_table.csv"
    summary_table.to_csv(output_file, index=False)
    
    print("\n" + "="*40)
    print(f"✅ Table generated: {output_file}")
    print("="*40)
    print(summary_table)

if __name__ == "__main__":
    main()