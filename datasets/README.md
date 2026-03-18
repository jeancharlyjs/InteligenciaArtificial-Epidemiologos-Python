# DATASETS EPIDEMIOLÓGICOS SIMULADOS

## Descripción
Estos datasets han sido generados para fines educativos en el curso de Python para Epidemiología.
Contienen datos simulados que representan escenarios realistas de vigilancia en salud pública.

## Archivos generados

### 1. pacientes_epidemiologia.csv
- **Descripción**: Datos individuales de pacientes con enfermedades bajo vigilancia
- **Registros**: 1,000
- **Columnas**: 23
- **Período**: Enero a Diciembre 2024
- **Variables**: Datos demográficos, clínicos, epidemiológicos y de desenlace

### 2. vigilancia_diaria.csv
- **Descripción**: Datos agregados diarios por enfermedad y región
- **Registros**: 10,980
- **Período**: Todo el año 2024 (365 días)
- **Variables**: Casos, hospitalizaciones, defunciones, tasas calculadas

### 3. vigilancia_semanal.csv
- **Descripción**: Datos agregados semanales (resumen de vigilancia_diaria)
- **Registros**: 1,560
- **Variables**: Totales semanales por enfermedad y región

### 4. encuesta_salud.csv
- **Descripción**: Datos de encuesta de salud poblacional
- **Registros**: 500
- **Variables**: Socioeconómicas, condiciones crónicas, hábitos, vacunación

### 5. laboratorio.csv
- **Descripción**: Resultados de pruebas de laboratorio
- **Registros**: 2,000
- **Variables**: Tipo de prueba, método, resultados, tiempos de procesamiento

### 6. Archivos TXT
- **definiciones_variables.txt**: Definiciones de variables epidemiológicas
- **umbrales_epidemiologicos.txt**: Umbrales para vigilancia y alertas
- **ejemplo_formato_plano.txt**: Ejemplo de datos en formato plano

## Uso educativo
Estos datasets están diseñados para:
1. Práctica de limpieza y validación de datos
2. Análisis exploratorio de datos en salud
3. Cálculo de indicadores epidemiológicos
4. Visualización de datos de salud pública
5. Desarrollo de sistemas de vigilancia

## Notas importantes
- Todos los datos son **simulados** y no representan información real
- Los patrones epidemiológicos (estacionalidad, distribución) son aproximaciones
- Diseñado específicamente para ejercicios de programación en Python
- Incluye errores y valores faltantes intencionales para práctica de limpieza

## Requisitos
- Python 3.8+
- Pandas
- NumPy

## Generación
Para regenerar los datasets:
```bash
python generar_datasets.py
```

---
Generado el: 2026-03-17 14:09:53
