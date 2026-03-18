# 📊 DATASETS PARA EL CURSO AI_EPI

Este directorio contiene datasets simulados para el curso "Inteligencia Artificial en Epidemiología con Python".

## 📁 ESTRUCTURA DE ARCHIVOS

### 📈 Archivos CSV (Datos principales):

1. **`01_casos_dengue_2024.csv`** - Casos diarios de dengue (84 días)
   - **Uso**: Módulos 1-4 (Análisis exploratorio)
   - **Filas**: 84 registros diarios
   - **Columnas**: 8 variables
   - **Características**: Incluye variables climáticas

2. **`02_pacientes_covid19.csv`** - Datos individuales de pacientes COVID-19
   - **Uso**: Módulos 8-10 (Modelos predictivos)
   - **Filas**: 50 pacientes
   - **Columnas**: 13 variables clínicas
   - **Características**: Comorbilidades, severidad, resultados

3. **`03_series_temporales_brotes.csv`** - Series temporales múltiples
   - **Uso**: Módulo 11 (Series temporales)
   - **Filas**: 59 días
   - **Columnas**: 8 variables
   - **Características**: 3 enfermedades + variables ambientales

4. **`04_redes_contacto_epidemiologia.csv`** - Red de contactos
   - **Uso**: Módulo 12 (Redes y grafos)
   - **Filas**: 50 personas
   - **Columnas**: 14 variables
   - **Características**: Contactos, tiempos, distancias, probabilidades

5. **`05_modelos_prediccion_epidemiologia.csv`** - Resultados de modelos
   - **Uso**: Módulo 14 (Evaluación de modelos)
   - **Filas**: 20 modelos
   - **Columnas**: 16 variables
   - **Características**: Métricas de evaluación de diferentes algoritmos

6. **`03_series_temporales_influenza.csv`** - Series de influenza estacional
   - **Uso**: Módulo 11 (Series temporales)
   - **Filas**: 61 días (Oct-Nov 2023)
   - **Columnas**: 9 variables
   - **Características**: Diferenciación influenza A/B, datos climáticos detallados

7. **`06_vacunacion_cobertura.csv`** - Cobertura de vacunación
   - **Uso**: Módulos 8-10 (Modelos predictivos)
   - **Filas**: 10 regiones
   - **Columnas**: 13 variables
   - **Características**: Datos poblacionales, cobertura por dosis, recursos

8. **`07_recursos_hospitalarios.csv`** - Recursos hospitalarios
   - **Uso**: Módulo 15-16 (Proyecto final)
   - **Filas**: 15 hospitales
   - **Columnas**: 19 variables
   - **Características**: Capacidad hospitalaria, recursos críticos, personal

### 📝 Archivos TXT (Documentación):

6. **`metadatos_epidemiologia.txt`** - Descripción detallada de todos los datasets
7. **`variables_clave_epidemiologia.txt`** - Guía de variables epidemiológicas
8. **`definiciones_variables.txt`** - Definiciones de variables (existente)
9. **`umbrales_epidemiologicos.txt`** - Umbrales para alertas (existente)
10. **`ejemplo_formato_plano.txt`** - Ejemplo de formato (existente)

### 📊 Datasets existentes del curso básico:

11. **`pacientes_epidemiologia.csv`** - 1,000 registros de pacientes
12. **`vigilancia_diaria.csv`** - 10,980 registros diarios
13. **`vigilancia_semanal.csv`** - 1,560 registros semanales
14. **`encuesta_salud.csv`** - 500 registros de encuestas
15. **`laboratorio.csv`** - 2,000 registros de laboratorio

## 🎯 USO POR MÓDULO

### **MÓDULOS BÁSICOS (1-5):**
- **Módulo 1-2**: `01_casos_dengue_2024.csv`, `02_pacientes_covid19.csv`
- **Módulo 3**: Todos los CSV para limpieza y EDA
- **Módulo 4**: `02_pacientes_covid19.csv` para probabilidades
- **Módulo 5**: `03_series_temporales_brotes.csv` para modelos SIR

### **MÓDULOS INTERMEDIOS (6-10):**
- **Módulo 6**: `03_series_temporales_brotes.csv` para SEIR
- **Módulo 7**: Simulaciones con múltiples datasets
- **Módulo 8**: `02_pacientes_covid19.csv` para regresión
- **Módulo 9**: `02_pacientes_covid19.csv` para árboles de decisión
- **Módulo 10**: `05_modelos_prediccion_epidemiologia.csv` para ensemble

### **MÓDULOS AVANZADOS (11-16):**
- **Módulo 11**: `03_series_temporales_brotes.csv` para series temporales
- **Módulo 12**: `04_redes_contacto_epidemiologia.csv` para redes
- **Módulo 13**: Todos los datasets para deep learning
- **Módulo 14**: `05_modelos_prediccion_epidemiologia.csv` para evaluación
- **Módulo 15-16**: Todos los datasets para proyecto final

## 🔧 CARACTERÍSTICAS DE LOS DATASETS

### **Diseñados para aprendizaje:**
- ✅ **Valores faltantes intencionales** - Para práctica de imputación
- ✅ **Errores de digitación** - Para práctica de limpieza
- ✅ **Outliers realistas** - Para práctica de detección
- ✅ **Formatos inconsistentes** - Para práctica de estandarización
- ✅ **Relaciones no lineales** - Para modelos complejos

### **Patrones epidemiológicos realistas:**
- 📈 **Estacionalidad** en enfermedades
- 🔄 **Autocorrelación** en series temporales
- 🤝 **Interacciones** entre variables
- 🎯 **Desbalance de clases** en resultados
- 🌡️ **Efectos ambientales** en transmisión

## 💻 CÓDIGO DE EJEMPLO PARA CARGAR DATOS

```python
import pandas as pd
import numpy as np

# Cargar dataset de dengue
df_dengue = pd.read_csv('01_casos_dengue_2024.csv', parse_dates=['fecha'])
print(f"Dengue: {df_dengue.shape[0]} filas, {df_dengue.shape[1]} columnas")

# Cargar pacientes COVID-19
df_covid = pd.read_csv('02_pacientes_covid19.csv')
print(f"COVID-19: {df_covid.shape[0]} pacientes")

# Cargar series temporales
df_series = pd.read_csv('03_series_temporales_brotes.csv', parse_dates=['fecha'])
print(f"Series: {df_series.shape[0]} días de datos")

# Ver metadatos
with open('metadatos_epidemiologia.txt', 'r') as f:
    print(f.read()[:500])  # Primeros 500 caracteres
```

## 📚 RECURSOS ADICIONALES

1. **Documentación**: Ver archivos TXT para definiciones detalladas
2. **Ejercicios**: Cada módulo incluye ejercicios con estos datasets
3. **Soluciones**: Se proporcionan soluciones paso a paso
4. **Extensiones**: Se sugieren proyectos adicionales con los datos

## ⚠️ NOTAS IMPORTANTES

- **Datos simulados**: Estos son datos educativos, no reales
- **Propósito educativo**: Diseñados específicamente para el curso
- **Licencia**: Uso libre para fines educativos
- **Atribución**: Por favor, menciona el curso si usas estos datos
- **Contribuciones**: Bienvenidas mejoras y extensiones

## 🚀 PRÓXIMOS PASOS

1. **Explorar** los datasets con pandas
2. **Leer** la documentación en los archivos TXT
3. **Seguir** los ejercicios de cada módulo
4. **Experimentar** con tus propios análisis
5. **Compartir** tus hallazgos y mejoras

---

*Última actualización: Marzo 2024*  
*Curso: Inteligencia Artificial en Epidemiología con Python*  
*Autor: Asistente AI para educación en salud pública*