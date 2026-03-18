# DATASETS PARA EL CURSO DE IA EN EPIDEMIOLOGÍA

## 📊 Descripción General

Este directorio contiene datasets simulados para el curso "Inteligencia Artificial en Epidemiología con Python". Los datos han sido generados para fines educativos y representan escenarios epidemiológicos realistas.

---

## 📁 Archivos Disponibles

### 1. `01_casos_dengue_2024.csv`
**Descripción**: Series temporales de casos de dengue por día
**Variables**:
- fecha: Fecha del registro (YYYY-MM-DD)
- casos_confirmados: Número de casos confirmados de dengue
- casos_sospechosos: Número de casos sospechosos
- hospitalizados: Número de pacientes hospitalizados
- fallecidos: Número de fallecidos
- temperatura_promedio: Temperatura promedio del día (°C)
- precipitacion_mm: Precipitación en milímetros
- region: Región geográfica

**Uso en el curso**: Módulos 3, 7, 11 (Análisis exploratorio, series temporales)

### 2. `02_pacientes_covid19.csv`
**Descripción**: Datos de pacientes con COVID-19
**Variables**:
- id_paciente: Identificador único del paciente
- edad: Edad del paciente
- sexo: Sexo (M: Masculino, F: Femenino)
- comorbilidades: Comorbilidades presentes
- severidad: Nivel de severidad (1-4)
- hospitalizado: 1=Hospitalizado, 0=No hospitalizado
- uci: 1=Requirió UCI, 0=No requirió UCI
- fallecido: 1=Fallecido, 0=No fallecido
- dias_sintomas: Días desde inicio de síntomas
- oxigeno_saturacion: Saturación de oxígeno (%)
- temperatura: Temperatura corporal (°C)
- region: Región de residencia
- vacunado: 1=Vacunado, 0=No vacunado

**Uso en el curso**: Módulos 4, 8, 9, 10 (Probabilidad, regresión, árboles, random forest)

### 3. `03_series_temporales_influenza.csv`
**Descripción**: Series temporales semanales de influenza
**Variables**:
- fecha: Fecha del registro (YYYY-MM-DD)
- casos_influenza_a: Casos de influenza tipo A
- casos_influenza_b: Casos de influenza tipo B
- total_casos: Total de casos de influenza
- temperatura: Temperatura promedio semanal (°C)
- humedad_relativa: Humedad relativa promedio (%)
- vacunados_semana: Número de vacunados en la semana
- brote_activo: 1=Brote activo, 0=Sin brote

**Uso en el curso**: Módulos 7, 11 (Simulación Monte Carlo, series temporales)

### 4. `04_factores_riesgo_diabetes.csv`
**Descripción**: Factores de riesgo para diabetes tipo 2
**Variables**:
- id_paciente: Identificador único
- edad: Edad del paciente
- sexo: Sexo (1=Masculino, 0=Femenino)
- imc: Índice de Masa Corporal
- presion_arterial_sistolica: Presión sistólica (mmHg)
- presion_arterial_diastolica: Presión diastólica (mmHg)
- colesterol_total: Colesterol total (mg/dL)
- trigliceridos: Triglicéridos (mg/dL)
- glucosa_ayunas: Glucosa en ayunas (mg/dL)
- diabetes_familiar: 1=Historial familiar, 0=Sin historial
- actividad_fisica: Nivel de actividad (1=Baja, 2=Moderada, 3=Alta)
- fumador: 1=Fumador, 0=No fumador
- diabetes_diagnosticada: 1=Diagnosticada, 0=No diagnosticada

**Uso en el curso**: Módulos 8, 9, 10 (Regresión logística, clasificación)

### 5. `05_prediccion_hospitalizacion.csv`
**Descripción**: Datos para predecir hospitalización por COVID-19
**Variables**:
- edad: Edad del paciente
- sexo: 1=Masculino, 0=Femenino
- comorbilidades_count: Número de comorbilidades
- severidad_sintomas: Severidad de síntomas (1-4)
- fiebre: 1=Presenta fiebre, 0=Sin fiebre
- tos: 1=Presenta tos, 0=Sin tos
- dificultad_respirar: 1=Dificultad respiratoria, 0=Sin dificultad
- oxigeno_saturacion: Saturación de oxígeno (%)
- linfocitos_count: Recuento de linfocitos (células/μL)
- proteina_c_reactiva: Proteína C reactiva (mg/L)
- d_dimero: D-dímero (ng/mL)
- hospitalizado: Variable objetivo (1=Sí, 0=No)

**Uso en el curso**: Módulos 9, 10, 14 (Árboles, random forest, evaluación)

---

## 🎯 Propósito Educativo

Estos datasets están diseñados para:

1. **Aprender limpieza de datos**: Contienen valores faltantes, errores y outliers
2. **Practicar análisis exploratorio**: Patrones, tendencias, correlaciones
3. **Implementar modelos predictivos**: Clasificación, regresión, series temporales
4. **Evaluar modelos**: Métricas de evaluación, validación cruzada
5. **Interpretar resultados**: Significado epidemiológico de los hallazgos

---

## ⚠️ Notas Importantes

1. **Datos simulados**: Estos no son datos reales de pacientes
2. **Fines educativos**: Para aprendizaje, no para investigación clínica
3. **Privacidad**: No contienen información personal identificable real
4. **Realismo**: Simulan patrones epidemiológicos reales
5. **Complejidad graduada**: Desde simple (dengue) hasta complejo (predicción)

---

## 🛠️ Cómo Usar

```python
import pandas as pd

# Cargar dataset
df = pd.read_csv('01_casos_dengue_2024.csv')

# Ver estructura
print(df.info())
print(df.head())

# Análisis básico
print(df.describe())
```

---

## 📚 Referencias

Los datasets simulan patrones basados en:
- OMS: Patrones epidemiológicos de enfermedades
- CDC: Estructura de datos de vigilancia
- Literatura científica: Factores de riesgo conocidos
- Experiencia clínica: Presentación de casos típicos

---

## 🔄 Actualizaciones

Los datasets pueden ser expandidos para:
- Más variables
- Mayor tamaño de muestra
- Nuevas enfermedades
- Datos geoespaciales
- Series temporales más largas

---

## 📞 Soporte

Para preguntas sobre los datasets, consultar los módulos del curso o contactar al instructor.

---

**Última actualización**: Marzo 2024
**Versión**: 1.0
**Curso**: Inteligencia Artificial en Epidemiología con Python