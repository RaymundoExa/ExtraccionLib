import pandas as pd

# Leer el Excel de ejemplo
df = pd.read_excel("Guía Libro Azul Diciembre 25.xls", sheet_name="Versiones")

print("="*80)
print("ESTRUCTURA DEL EXCEL DE EJEMPLO")
print("="*80)
print(f"\nColumnas: {list(df.columns)}")
print(f"Total de filas: {len(df)}")

print("\nPRIMERAS 30 FILAS COMPLETAS:")
print("="*80)
for i in range(min(30, len(df))):
    print(f"\nFila {i}:")
    for col in df.columns:
        valor = df.iloc[i][col]
        print(f"  {col}: {valor}")

print("\n" + "="*80)
print("VISTA EN TABLA:")
print("="*80)
print(df.head(30).to_string(index=True))
