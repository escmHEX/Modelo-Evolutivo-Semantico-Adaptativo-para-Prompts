import pandas as pd

# 1. Load csv files
df_diversity = pd.read_csv('diversity_global_table.csv')
df_comparison = pd.read_csv('comparison_table.csv')

# 2. Merge dataframes with common columns
merged_df = pd.merge(df_diversity, df_comparison, on=['Text_ID', 'Implementation'])

# 3. Save result on new csv
merged_df.to_csv('merged_data.csv', index=False)

# Print firsts rows
print(merged_df.head())