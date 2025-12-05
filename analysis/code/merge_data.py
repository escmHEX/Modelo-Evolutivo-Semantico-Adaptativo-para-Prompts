import pandas as pd

# 1. Cargar los archivos CSV
df_diversity = pd.read_csv('diversity_global_table.csv')
df_comparison = pd.read_csv('comparison_table.csv')

# 2. Unir los dataframes (merge) usando las columnas comunes como clave
# Esto alineará las filas donde 'Text_ID' e 'Implementation' coincidan
merged_df = pd.merge(df_diversity, df_comparison, on=['Text_ID', 'Implementation'])

# 3. Guardar el resultado en un nuevo CSV
merged_df.to_csv('merged_data.csv', index=False)

# Mostrar las primeras filas para verificar
print(merged_df.head())