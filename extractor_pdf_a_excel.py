"""
Sistema de extracción de datos de PDF escaneado a Excel
Usa OCR con Tesseract y preprocesamiento de imágenes para mejorar precisión
"""

import cv2
import numpy as np
from PIL import Image
import pytesseract
from pdf2image import convert_from_path
import pandas as pd
import re
from typing import List, Dict, Tuple
import os
import sys
from openpyxl import load_workbook


def texto_consola(valor):
    encoding = sys.stdout.encoding or "utf-8"
    return str(valor).encode(encoding, errors="replace").decode(encoding, errors="replace")


class PDFExtractor:
    def __init__(self, tesseract_path=None):
        """
        Inicializa el extractor
        Args:
            tesseract_path: Ruta al ejecutable de Tesseract (si no está en PATH)
        """
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        
        self.datos_extraidos = []
    
    def preprocesar_imagen(self, imagen: Image.Image) -> np.ndarray:
        """
        Preprocesa la imagen para mejorar la calidad del OCR:
        - Aumenta resolución (upscaling)
        - Convierte a escala de grises
        - Aumenta contraste agresivamente
        - Elimina ruido
        - Endereza si está inclinada
        - Aplica sharpening
        """
        # Convertir PIL a OpenCV
        img_array = np.array(imagen)
        
        # UPSCALING: Aumentar resolución 2x para mejor OCR
        height, width = img_array.shape[:2]
        img_array = cv2.resize(img_array, (width*2, height*2), interpolation=cv2.INTER_CUBIC)
        
        # Convertir a escala de grises
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array
        
        # Detectar y corregir inclinación
        gray = self.corregir_inclinacion(gray)
        
        # Eliminar ruido inicial con filtro bilateral (preserva bordes)
        denoised = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Aumentar contraste con CLAHE agresivo
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced = clahe.apply(denoised)
        
        # Aplicar umbralización adaptativa mejorada
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 15, 10
        )
        
        # Invertir si el fondo es oscuro
        if np.mean(binary) < 127:
            binary = cv2.bitwise_not(binary)
        
        # Eliminar ruido con operaciones morfológicas
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # Aplicar sharpening para mejorar definición de texto
        kernel_sharpen = np.array([[-1,-1,-1],
                                   [-1, 9,-1],
                                   [-1,-1,-1]])
        sharpened = cv2.filter2D(binary, -1, kernel_sharpen)
        
        return sharpened
    
    def corregir_inclinacion(self, imagen: np.ndarray) -> np.ndarray:
        """
        Detecta y corrige la inclinación de la imagen
        """
        try:
            # Detectar bordes
            edges = cv2.Canny(imagen, 50, 150, apertureSize=3)
            
            # Detectar líneas con transformada de Hough
            lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
            
            if lines is not None and len(lines) > 0:
                # Calcular ángulo promedio
                angles = []
                for rho, theta in lines[:20, 0]:
                    angle = np.degrees(theta) - 90
                    if abs(angle) < 45:  # Ignorar líneas muy inclinadas
                        angles.append(angle)
                
                if angles:
                    angle_medio = np.median(angles)
                    
                    # Rotar imagen si la inclinación es significativa
                    if abs(angle_medio) > 0.5:
                        (h, w) = imagen.shape[:2]
                        center = (w // 2, h // 2)
                        M = cv2.getRotationMatrix2D(center, angle_medio, 1.0)
                        imagen = cv2.warpAffine(
                            imagen, M, (w, h),
                            flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE
                        )
        except Exception as e:
            print(f"Advertencia: No se pudo corregir inclinación: {e}")
        
        return imagen
    
    def extraer_texto_ocr(self, imagen_procesada: np.ndarray) -> str:
        """
        Extrae texto de la imagen usando Tesseract OCR con múltiples configuraciones
        """
        # Convertir de vuelta a PIL para pytesseract
        img_pil = Image.fromarray(imagen_procesada)
        
        # Probar con configuración optimizada para tablas
        # PSM 6 = Asume un bloque uniforme de texto
        # OEM 1 = Neural nets LSTM engine only (más preciso)
        custom_config = r'--oem 1 --psm 6 -l spa'
        
        texto = pytesseract.image_to_string(img_pil, config=custom_config)
        
        # Si no se obtuvo buen resultado, probar con PSM 4 (columna única de texto)
        if len(texto.strip()) < 50:
            custom_config = r'--oem 1 --psm 4 -l spa'
            texto = pytesseract.image_to_string(img_pil, config=custom_config)
        
        return texto
    
    def parsear_linea_datos(self, linea: str, contexto_marca=None) -> Dict:
        """
        Parsea una línea de texto y extrae los campos estructurados según la jerarquía:
        TIPO 1 = Marca (ACURA)
        TIPO 2 = Modelo (ADX, ILX)
        TIPO 3 = Año + Modelo (2025 ADX) + "Unidades Nuevas/Usadas" en Preciobase
        TIPO 4 = Versión específica con precios numéricos
        TIPO 0 = Línea vacía
        """
        linea = linea.strip()
        
        if not linea or len(linea) < 2:
            # TIPO 0: Línea vacía
            return {
                'Tipo': 0,
                'Clase': None,
                'Versiones': None,
                'Preciobase': None,
                'Preciobase2': None
            }
        
        # TIPO 1: MARCA (solo palabras específicas de marcas conocidas)
        # Ejemplo: "ACURA", "BMW", "FORD", etc.
        marcas_conocidas = ['ACURA', 'BMW', 'FORD', 'CHEVROLET', 'HONDA', 'TOYOTA', 
                           'NISSAN', 'MAZDA', 'KIA', 'HYUNDAI', 'VOLKSWAGEN', 'AUDI',
                           'MERCEDES-BENZ', 'MERCEDES', 'LEXUS', 'INFINITI']
        
        if linea in marcas_conocidas or (re.match(r'^[A-Z\-]+$', linea) and len(linea) >= 4 and len(linea) <= 20):
            # Si es una palabra larga en mayúsculas, probablemente sea marca
            if len(linea) >= 5 or linea in marcas_conocidas:
                return {
                    'Tipo': 1,
                    'Clase': None,
                    'Versiones': linea,
                    'Preciobase': None,
                    'Preciobase2': None
                }
        
        # Detectar "Unidades Nuevas" o "Unidades Usadas"
        unidades_match = re.search(r'(Unidades\s+(Nuevas|Usadas))', linea, re.IGNORECASE)
        
        # TIPO 3: AÑO + MODELO con "Unidades Nuevas/Usadas"
        # Ejemplo: "2025 ADX Unidades Nuevas" -> Versiones="2025 ADX", Preciobase="Unidades Nuevas"
        match_anio_unidades = re.match(r'^(\d{4})\s+([A-Z\-]+)', linea)
        if match_anio_unidades and unidades_match:
            anio = match_anio_unidades.group(1)
            modelo = match_anio_unidades.group(2)
            unidades_texto = unidades_match.group(1)
            
            return {
                'Tipo': 3,
                'Clase': None,
                'Versiones': f"{anio} {modelo}",
                'Preciobase': unidades_texto,
                'Preciobase2': None
            }
        
        # TIPO 3: AÑO + MODELO sin "Unidades"
        # Ejemplo: "2019 ILX" -> Versiones="2019 ILX", Preciobase=vacío
        if match_anio_unidades:
            anio = match_anio_unidades.group(1)
            modelo = match_anio_unidades.group(2)
            
            return {
                'Tipo': 3,
                'Clase': None,
                'Versiones': f"{anio} {modelo}",
                'Preciobase': None,
                'Preciobase2': None
            }
        
        # TIPO 2: MODELO (palabra corta en mayúsculas sin año, 2-8 caracteres)
        # Ejemplo: "ADX", "ILX", "INTEGRA", "MDX", "RDX"
        if re.match(r'^[A-Z\-]+$', linea) and 2 <= len(linea) <= 8:
            return {
                'Tipo': 2,
                'Clase': None,
                'Versiones': linea,
                'Preciobase': None,
                'Preciobase2': None
            }
        
        # TIPO 4: VERSIÓN ESPECÍFICA con precios
        # Ejemplo: "5p Advance L4/1.5/T Aut 899,900" o "5p Advance L4/1.5/T Aut 722,000 632,000"
        
        # Extraer precios con formato: 899,900 o 899900
        precios = re.findall(r'(\d{1,3}(?:,\d{3})+|\d{6,})', linea)
        precios_limpios = []
        
        for precio in precios:
            precio_num = precio.replace(',', '')
            if precio_num.isdigit():
                num = int(precio_num)
                # Filtrar solo precios realistas de autos (100k - 10M)
                if 100000 <= num <= 10000000:
                    precios_limpios.append(num)
        
        # Si tiene precios, es TIPO 4
        if precios_limpios:
            # Extraer la versión: todo el texto antes de los precios
            version = linea
            for precio in precios:
                version = version.replace(precio, '')
            
            # Limpiar la versión
            version = version.strip()
            version = re.sub(r'\s+', ' ', version)
            version = re.sub(r'[\-\s]+$', '', version)
            
            return {
                'Tipo': 4,
                'Clase': None,
                'Versiones': version,
                'Preciobase': precios_limpios[0] if len(precios_limpios) > 0 else None,
                'Preciobase2': precios_limpios[1] if len(precios_limpios) > 1 else None
            }
        
        # Si no coincide con ningún patrón, ignorar
        return None
    
    def procesar_pdf(self, archivo_pdf: str, pagina_inicio=1, pagina_fin=None, 
                     poppler_path=None) -> List[Dict]:
        """
        Procesa el PDF completo y extrae datos estructurados
        
        Args:
            archivo_pdf: Ruta al PDF
            pagina_inicio: Primera página a procesar
            pagina_fin: Última página a procesar (None = todas)
            poppler_path: Ruta a poppler (necesario en Windows)
        """
        print(f"Procesando PDF: {texto_consola(archivo_pdf)}")
        print(f"Convirtiendo páginas a imágenes...")
        
        # Convertir PDF a imágenes con mayor DPI
        if pagina_fin:
            images = convert_from_path(
                archivo_pdf,
                first_page=pagina_inicio,
                last_page=pagina_fin,
                dpi=400,  # Mayor resolución para mejor OCR
                poppler_path=poppler_path
            )
        else:
            images = convert_from_path(
                archivo_pdf,
                first_page=pagina_inicio,
                dpi=400,
                poppler_path=poppler_path
            )
        
        print(f"Total de páginas a procesar: {len(images)}")
        
        self.datos_extraidos = []
        
        for i, imagen in enumerate(images, start=pagina_inicio):
            print(f"Procesando página {i}...", end=" ")
            
            # Preprocesar imagen
            img_procesada = self.preprocesar_imagen(imagen)
            
            # Extraer texto con OCR
            texto = self.extraer_texto_ocr(img_procesada)
            
            # Parsear líneas
            lineas = texto.split('\n')
            datos_pagina = 0
            
            for linea in lineas:
                datos = self.parsear_linea_datos(linea)
                if datos:
                    self.datos_extraidos.append(datos)
                    datos_pagina += 1
            
            print(f"✓ ({datos_pagina} registros extraídos)")
        
        # Post-procesamiento: Limpiar TIPO 0 innecesarios
        # Solo mantener TIPO 0 cuando separa marcas (antes de TIPO 1)
        datos_limpios = []
        for i, dato in enumerate(self.datos_extraidos):
            if dato['Tipo'] == 0:
                # Solo agregar TIPO 0 si el siguiente elemento es TIPO 1 (nueva marca)
                if i + 1 < len(self.datos_extraidos) and self.datos_extraidos[i + 1]['Tipo'] == 1:
                    datos_limpios.append(dato)
            else:
                datos_limpios.append(dato)
        
        self.datos_extraidos = datos_limpios
        
        print(f"\nTotal de registros extraídos: {len(self.datos_extraidos)}")
        return self.datos_extraidos
    
    def exportar_a_excel(self, archivo_salida: str):
        """
        Exporta los datos extraídos a Excel con la estructura deseada
        """
        if not self.datos_extraidos:
            print("No hay datos para exportar")
            return
        
        df = pd.DataFrame(self.datos_extraidos)
        
        # Asegurar el orden de las columnas
        columnas_ordenadas = ['Tipo', 'Clase', 'Versiones', 'Preciobase', 'Preciobase2']
        df = df[columnas_ordenadas]
        
        # Exportar a Excel
        df.to_excel(archivo_salida, sheet_name='Versiones', index=False)

        # Evitar que Excel intente leer valores OCR que empiezan con "=" como formulas.
        # Si quedan como formulas invalidas, Excel muestra "contenido reparado" al abrir.
        wb = load_workbook(archivo_salida)
        ws = wb['Versiones']
        formulas_corregidas = 0
        for row in ws.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith('='):
                    cell.data_type = 's'
                    formulas_corregidas += 1
        if formulas_corregidas:
            wb.save(archivo_salida)

        print(f"\n✓ Datos exportados a: {archivo_salida}")
        print(f"  Total de filas: {len(df)}")


def main():
    """
    Función principal - Ejemplo de uso
    """
    print("="*80)
    print("EXTRACTOR DE PDF ESCANEADO A EXCEL")
    print("="*80)
    
    # Configuración
    candidatos_pdf = [
        archivo for archivo in os.listdir(".")
        if archivo.lower().endswith(".pdf") and "ebc" in archivo.lower()
    ]
    if not candidatos_pdf:
        raise FileNotFoundError("No se encontro ningun PDF EBC en esta carpeta")

    archivo_pdf = max(candidatos_pdf, key=os.path.getmtime)
    archivo_excel_salida = "GuiaEBC_Extraida.xlsx"
    print(f"PDF detectado: {texto_consola(archivo_pdf)}")
    
    # IMPORTANTE: En Windows necesitas instalar poppler
    # Descarga: https://github.com/oschwartz10612/poppler-windows/releases/
    # Descomprime y proporciona la ruta a la carpeta bin
    poppler_path = r"C:\Users\rrojas\Documents\ExtraccionLib\poppler\poppler-24.08.0\Library\bin"
    
    # IMPORTANTE: Instalar Tesseract OCR
    # Descarga: https://github.com/UB-Mannheim/tesseract/wiki
    tesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    
    # Crear extractor
    extractor = PDFExtractor(tesseract_path=tesseract_path)
    
    # Procesar todas las páginas del PDF
    print("\n*** PROCESANDO TODAS LAS PÁGINAS DEL PDF ***")
    print("    Esto puede tomar entre 40-60 minutos...\n")
    
    try:
        extractor.procesar_pdf(
            archivo_pdf,
            pagina_inicio=1,
            pagina_fin=None,  # Procesar todas las páginas
            poppler_path=poppler_path
        )
        
        # Exportar resultados
        extractor.exportar_a_excel(archivo_excel_salida)
        
        print("\n" + "="*80)
        print("PROCESO COMPLETADO EXITOSAMENTE")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nVerifica que:")
        print("1. Tesseract OCR esté instalado")
        print("2. Poppler esté instalado (Windows)")
        print("3. Las rutas en el código sean correctas")


if __name__ == "__main__":
    main()
