import pandas as pd

# Leer el Excel generado
df = pd.read_excel("GuiaEBC_Extraida.xlsx", sheet_name="Versiones")

print("="*80)
print("DATOS EXTRAÍDOS - COMPARACIÓN CON ESTRUCTURA CORRECTA")
print("="*80)
print(f"Total de registros: {len(df)}")

print("\nPRIMERAS 40 FILAS:")
print("="*80)
for i in range(min(40, len(df))):
    tipo = df.iloc[i]['Tipo']
    clase = df.iloc[i]['Clase']
    versiones = df.iloc[i]['Versiones']
    preciobase = df.iloc[i]['Preciobase']
    preciobase2 = df.iloc[i]['Preciobase2']
    
    print(f"Fila {i:2d} | Tipo:{tipo} | Clase:{clase} | Versiones:{versiones} | Precio1:{preciobase} | Precio2:{preciobase2}")

print("\n" + "="*80)
print("CONTEO POR TIPO:")
print("="*80)
print(df['Tipo'].value_counts().sort_index())
