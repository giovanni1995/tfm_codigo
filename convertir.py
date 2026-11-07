import os
import sys
import pandas as pd

# Archivo por defecto o parámetro recibido por consola
archivo_excel = "dataset_prb.xlsx"
if len(sys.argv) > 1:
    archivo_excel = sys.argv[1]
elif not os.path.exists(archivo_excel) and os.path.exists("Trafico DMQ.xlsx"):
    archivo_excel = "Trafico DMQ.xlsx"

if not os.path.exists(archivo_excel):
    print(f"Error: No se encontró el archivo '{archivo_excel}'.")
    sys.exit(1)

print(f"Leyendo '{archivo_excel}'... (puede tardar un momento)")
df = pd.read_excel(archivo_excel)  # una sola vez, puede tardar

# Revisar que la fecha y los números se leyeron bien
if "fecha" in df.columns:
    df["fecha"] = pd.to_datetime(df["fecha"], dayfirst=True)

print("\n--- Tipos de datos detectados ---")
print(df.dtypes)

print("\n--- Primeras filas ---")
print(df.head())

nombre_base = os.path.splitext(archivo_excel)[0]
archivo_parquet = f"{nombre_base}.parquet"
archivo_csv = f"{nombre_base}.csv"

print(f"\nExportando a '{archivo_parquet}'...")
df.to_parquet(archivo_parquet, index=False)              # para trabajar

print(f"Exportando a '{archivo_csv}'...")
df.to_csv(archivo_csv, index=False, encoding="utf-8")    # por si alguien lo necesita

print(f"\n¡Conversión finalizada con éxito! Archivos generados: {archivo_parquet} y {archivo_csv}")
