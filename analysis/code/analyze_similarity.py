import glob
import json
import pandas as pd
import numpy as np
import nltk
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import word_tokenize

# --- SETUP NLTK ---
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

# --- PATH CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# Definitive Path
DEFINITIVE_PATH = PROJECT_ROOT / "experiments" / "exec" / "final_runs"
# Preliminary Path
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

def clean_text(text):
    """Normalize text: lowercase and basic whitespace cleaning."""
    if not text: return ""
    return text.lower().replace('\n', ' ').strip()

# --- METRIC FUNCTIONS ---

def calculate_jaccard(text1, text2):
    """
    Calculates Jaccard Similarity between two texts using word sets.
    Jaccard = Intersection / Union
    Values close to 1.0 indicate high lexical overlap (copying).
    """
    # Tokenize to ensure punctuation isn't glued to words
    tokens1 = set(word_tokenize(clean_text(text1)))
    tokens2 = set(word_tokenize(clean_text(text2)))
    
    if not tokens1 and not tokens2: return 0.0
    
    intersection = tokens1.intersection(tokens2)
    union = tokens1.union(tokens2)
    
    return len(intersection) / len(union) if union else 0.0

def calculate_tfidf_similarity(generated_texts, reference_text):
    """
    Calculates the average Cosine Similarity using TF-IDF vectors.
    1. Fits a TF-IDF vectorizer on the Corpus = [Reference] + Generated Texts.
    2. Computes the cosine similarity of each generated text vector against the reference vector.
    3. Returns the mean similarity.
    """
    # Normalize inputs
    clean_ref = clean_text(reference_text)
    clean_gen = [clean_text(t) for t in generated_texts]
    
    # Corpus for this specific run
    corpus = [clean_ref] + clean_gen
    
    # Vectorize (Stop words removed to focus on content words)
    vectorizer = TfidfVectorizer(stop_words='english')
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        # Handle case where texts might be empty or only stopwords
        return 0.0
    
    # The first vector is the reference
    ref_vector = tfidf_matrix[0:1]
    
    # The rest are generated texts
    gen_vectors = tfidf_matrix[1:]
    
    # Calculate cosine similarity between Reference and ALL generated texts
    # Returns a list of similarities
    similarities = cosine_similarity(ref_vector, gen_vectors)
    
    # Return average
    return np.mean(similarities)

# --- PROCESSING LOGIC ---

def process_folder(base_path, impl_name, json_filename):
    """Traverses folders and computes similarity metrics."""
    data_rows = []
    
    # Update search path logic to be robust
    if not base_path.exists():
        print(f"Error: Path does not exist: {base_path}")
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
            if not ref_path.exists(): 
                ref_path = dir_obj / "reference_text.txt"
            
            if not ref_path.exists():
                continue
            
            ref_text = ref_path.read_text(encoding="utf-8").strip()
            text_id = identify_text(ref_text)
            
            # Load Population
            with open(file_path, 'r', encoding='utf-8') as f:
                population = json.load(f)
            
            texts = [ind.get('generated_data', '') for ind in population]
            texts = [t for t in texts if t] # Filter empty
            
            if not texts: continue

            # Calculate Metrics
            # 1. Jaccard (Mean of individual Jaccards)
            jaccard_scores = [calculate_jaccard(t, ref_text) for t in texts]
            avg_jaccard = np.mean(jaccard_scores)
            
            # 2. TF-IDF Cosine Similarity
            avg_tfidf = calculate_tfidf_similarity(texts, ref_text)
            
            data_rows.append({
                "Implementation": impl_name,
                "Text_ID": text_id,
                "Run_ID": dir_obj.name,
                "Jaccard_Sim": avg_jaccard,
                "TFIDF_Sim": avg_tfidf
            })
            
            print(f"   > {text_id}: Jaccard={avg_jaccard:.3f}, TF-IDF={avg_tfidf:.3f}")
            
        except Exception as e:
            print(f"Error in {file_path}: {e}")
            
    return data_rows

# --- MAIN ---

def main():
    print(">>> Starting Similarity Analysis (Originality Check)...")
    
    results_prelim = process_folder(PRELIMINARY_PATH, "Preliminary", JSON_FILE_PRELIM)
    results_def = process_folder(DEFINITIVE_PATH, "Definitive", JSON_FILE_DEF)
    
    all_results = results_prelim + results_def
    df = pd.DataFrame(all_results)
    
    if df.empty:
        print("No data processed.")
        return

    # Create Summary Table (Averages)
    summary = df.groupby(["Text_ID", "Implementation"]).agg({
        "Jaccard_Sim": "mean",
        "TFIDF_Sim": "mean"
    }).reset_index()
    
    # Save results
    df.to_csv("similarity_results_raw.csv", index=False)
    summary.to_csv("similarity_comparison_table.csv", index=False)
    
    print("\n" + "="*50)
    print("✅ Similarity Analysis Complete.")
    print("Files created: 'similarity_comparison_table.csv' and 'similarity_results_raw.csv'")
    print("="*50)
    print(summary)

if __name__ == "__main__":
    main()