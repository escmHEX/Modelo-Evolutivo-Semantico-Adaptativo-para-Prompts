import glob
import json
import torch
from pathlib import Path
from bert_score import score as bert_score_func

# --- PATH CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# Definitive Path (MESAP)
DEFINITIVE_PATH = PROJECT_ROOT / "experiments" / "exec" / "final_runs"
# Preliminary Path (MDPI)
PRELIMINARY_PATH = Path("/home/colossus/LLM/MDPI-EVOLMD/experiments archives/exp_memoria/exec_preliminar")

# Final population filenames
JSON_FILE_PRELIM = "data_final_evaluada.json"
JSON_FILE_DEF = "population_final.json"

# --- TEXT MAPPING ---
TEXT_MAPPING = {
    "brother just look italy": "Texto 1",
    "this quarantine has kicked": "Texto 2",
    "update our action center": "Texto 3"
}

def identify_text(ref_content):
    """Identifies the reference text ID based on content matching."""
    content_lower = ref_content.lower()
    for snippet, name in TEXT_MAPPING.items():
        if snippet in content_lower:
            return name
    return "Texto_Desconocido"

# --- METRIC & CLASSIFICATION FUNCTIONS ---

def batch_calculate_bertscore(candidates, reference, model="bert-base-uncased"):
    """
    Recalculates Raw BERTScore F1 for a batch of texts.
    This is necessary for the Definitive proposal because its stored fitness 
    includes penalties, and we need the raw score for fair comparison.
    """
    if not candidates: return []
    refs = [reference] * len(candidates)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        # Returns P, R, F1. We are interested in F1.
        _, _, F1 = bert_score_func(candidates, refs, model_type=model, lang="en", verbose=False, device=device)
        return F1.tolist()
    except Exception as e:
        print(f"Error calculating BERTScore: {e}")
        return [0.0] * len(candidates)

def classify_range(score):
    """Classifies the score into the specific ranges of interest."""
    if 0.8 <= score <= 0.9:  # Extended slightly to include exactly 0.9 if it happens
        return "Range_0.9_0.8"
    elif 0.7 <= score < 0.8:
        return "Range_0.8_0.7"
    elif 0.6 <= score < 0.7:
        return "Range_0.7_0.6"
    else:
        return None  # Out of range

# --- PROCESSING LOGIC ---

def process_implementation(base_path, impl_name, json_filename):
    """
    Traverses folders, extracts individuals, and calculates their raw scores.
    Returns a flat list of candidates.
    """
    candidates = []
    
    # Check if path exists
    if not base_path.exists():
        print(f"⚠️ Warning: Path not found: {base_path}")
        return []

    search_pattern = str(Path(base_path) / "**" / json_filename)
    files = glob.glob(search_pattern, recursive=True)
    
    print(f"--- Processing {impl_name}: {len(files)} runs found ---")
    
    for file_path in files:
        try:
            path_obj = Path(file_path)
            dir_obj = path_obj.parent
            
            # 1. Load Reference Text
            ref_path = dir_obj / "reference.txt"
            if not ref_path.exists(): ref_path = dir_obj / "reference_text.txt"
            if not ref_path.exists(): continue
            
            ref_text = ref_path.read_text(encoding="utf-8").strip()
            text_id = identify_text(ref_text)
            
            # 2. Load Population
            with open(file_path, 'r', encoding='utf-8') as f:
                population = json.load(f)
            
            # Filter valid individuals (those with generated data)
            valid_inds = [ind for ind in population if ind.get('generated_data')]
            if not valid_inds: continue
            
            texts = [ind['generated_data'] for ind in valid_inds]
            
            # 3. Get RAW Score
            if impl_name == "Definitive":
                # Must recalculate to remove penalties
                raw_scores = batch_calculate_bertscore(texts, ref_text)
            else:
                # In preliminary, fitness IS raw score
                raw_scores = [ind.get('fitness', 0.0) for ind in valid_inds]
            
            # 4. Classify and Package
            count_kept = 0
            for ind, score in zip(valid_inds, raw_scores):
                rango = classify_range(score)
                
                if rango:
                    candidate = {
                        "Implementation": impl_name,
                        "Text_ID": text_id,
                        "Run_ID": dir_obj.name, # Timestamp folder name
                        "Range": rango,
                        "Raw_Score": round(score, 5),
                        "Generated_Data": ind.get('generated_data', '')
                    }
                    candidates.append(candidate)
                    count_kept += 1
            
            print(f"   > {text_id} ({dir_obj.name[-5:]}): {count_kept} candidates extracted.")
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            
    return candidates

# --- MAIN EXECUTION ---

def main():
    print(">>> Starting Qualitative Candidate Extraction...")
    
    # 1. Extract All
    cands_prelim = process_implementation(PRELIMINARY_PATH, "Preliminary", JSON_FILE_PRELIM)
    cands_def = process_implementation(DEFINITIVE_PATH, "Definitive", JSON_FILE_DEF)
    
    all_data = cands_prelim + cands_def
    
    if not all_data:
        print("No candidates found in the specified ranges.")
        return

    # 2. Organize Hierarchically
    # Structure: Text -> Implementation -> Run -> Range -> List of Individuals
    organized = {}
    
    for item in all_data:
        tid = item['Text_ID']
        imp = item['Implementation']
        run = item['Run_ID']
        rng = item['Range']
        
        # Initialize levels if they don't exist
        if tid not in organized: organized[tid] = {}
        if imp not in organized[tid]: organized[tid][imp] = {}
        if run not in organized[tid][imp]: organized[tid][imp][run] = {}
        if rng not in organized[tid][imp][run]: organized[tid][imp][run][rng] = []
        
        # Store individual (cleaned of structural metadata)
        ind_data = {
            "Score": item['Raw_Score'],
            "Data": item['Generated_Data']
        }
        organized[tid][imp][run][rng].append(ind_data)

    # 3. Sort and Save Files
    print("\n>>> Saving JSON Catalogs...")
    
    for tid, content in organized.items():
        # Sort internal lists by Score descending
        for imp in content:
            for run in content[imp]:
                for rng in content[imp][run]:
                    content[imp][run][rng].sort(key=lambda x: x['Score'], reverse=True)
        
        # Clean filename
        filename = f"catalog_{tid}.json"
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(content, f, indent=2, ensure_ascii=False)
            
        print(f"✅ Catalog generated: {filename}")

if __name__ == "__main__":
    main()