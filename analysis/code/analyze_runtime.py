import glob
import pandas as pd
from pathlib import Path

# --- PATH CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent

# Preliminary Path (MDPI) - Reads from disk
PRELIMINARY_PATH = Path("/home/colossus/LLM/MDPI-EVOLMD/experiments archives/exp_memoria/exec_preliminar")

# --- MANUAL DATA INJECTION (DEFINITIVE) ---
# Data provided from experiment logs
# Mapping: Run_ID -> Total Seconds
DEFINITIVE_LOGS = {
    # Text 1 
    "2025-11-16_23-49-26": 38437.70,
    "2025-11-17_10-30-09": 51289.50,
    "2025-11-18_00-45-03": 37643.45,
    
    # Text 2 
    "2025-11-18_11-12-32": 36882.63,
    "2025-11-18_21-27-20": 33967.92,
    "2025-11-19_06-53-32": 38101.05,
    
    # Text 3
    "2025-11-19_17-28-37": 34745.79,
    "2025-11-20_03-07-47": 33783.18,
    "2025-11-20_12-30-56": 33331.21
}

# Explicit mapping for Manual Data
RUN_TO_TEXT_MAP = {
    "2025-11-16_23-49-26": "Texto 1",
    "2025-11-17_10-30-09": "Texto 1 ",
    "2025-11-18_00-45-03": "Texto 1",
    "2025-11-18_11-12-32": "Texto 2",
    "2025-11-18_21-27-20": "Texto 2",
    "2025-11-19_06-53-32": "Texto 2",
    "2025-11-19_17-28-37": "Texto 3",
    "2025-11-20_03-07-47": "Texto 3",
    "2025-11-20_12-30-56": "Texto 3"
}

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

def parse_runtime_file(file_path):
    """Parses total_sec from runtime.txt"""
    data = {}
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if '=' in line:
                    key, val = line.strip().split('=', 1)
                    try:
                        data[key.strip()] = float(val.strip())
                    except ValueError:
                        continue
    except Exception:
        pass
    return data

# --- PROCESSING LOGIC ---

def process_preliminary(base_path):
    """Reads runtime.txt files from disk for Preliminary."""
    data_rows = []
    search_pattern = str(base_path / "**" / "runtime.txt")
    files = glob.glob(search_pattern, recursive=True)
    
    print(f"--- Processing Preliminary: {len(files)} runs found ---")
    
    for file_path in files:
        try:
            path_obj = Path(file_path)
            dir_obj = path_obj.parent
            
            # Identify Text
            ref_path = dir_obj / "reference.txt"
            if not ref_path.exists(): ref_path = dir_obj / "reference_text.txt"
            
            if ref_path.exists():
                ref_text = ref_path.read_text(encoding="utf-8").strip()
                text_id = identify_text(ref_text)
            else:
                text_id = "Unknown"
            
            # Read Time
            times = parse_runtime_file(path_obj)
            total_sec = times.get('total_sec', 0.0)
            
            if total_sec > 0:
                data_rows.append({
                    "Implementation": "Preliminar",
                    "Text_ID": text_id,
                    "Run_ID": dir_obj.name,
                    "Total_Seconds": total_sec,
                    "Total_Hours": total_sec / 3600.0
                })
        except Exception as e:
            print(f"Error: {e}")
            
    return data_rows

def process_definitive_manual():
    """Uses hardcoded data for Definitive."""
    data_rows = []
    print(f"--- Processing Definitive: {len(DEFINITIVE_LOGS)} runs (Manual Data) ---")
    
    for run_id, seconds in DEFINITIVE_LOGS.items():
        text_id = RUN_TO_TEXT_MAP.get(run_id, "Unknown")
        
        data_rows.append({
            "Implementation": "Definitiva",
            "Text_ID": text_id,
            "Run_ID": run_id,
            "Total_Seconds": seconds,
            "Total_Hours": seconds / 3600.0
        })
    return data_rows

# --- MAIN ---

def main():
    print(">>> Starting Runtime Efficiency Analysis...")
    
    # 1. Process Data
    prelim_data = process_preliminary(PRELIMINARY_PATH)
    def_data = process_definitive_manual()
    
    all_data = prelim_data + def_data
    df = pd.DataFrame(all_data)
    
    if df.empty:
        print("No data.")
        return

    # 2. Summary
    summary = df.groupby(["Implementation"]).agg({
        "Total_Hours": ["mean", "std"],
        "Total_Seconds": ["mean"]
    }).reset_index()
    
    # Flatten columns
    summary.columns = ['_'.join(col).strip() if col[1] else col[0] for col in summary.columns.values]
    
    # Calculate Per-Generation Estimate (assuming 100 gens)
    summary["Avg_Sec_Per_Gen"] = summary["Total_Seconds_mean"] / 100.0
    
    # Save
    summary.to_csv("runtime_comparison.csv", index=False)
    
    print("\n" + "="*50)
    print("✅ Analysis Complete. Saved to 'runtime_comparison.csv'")
    print("="*50)
    print(summary.to_string())

if __name__ == "__main__":
    main()