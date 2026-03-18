#!/usr/bin/env python3
"""
EJEMPLOS DE CÓDIGO PARA TRABAJAR CON LOS DATASETS EPIDEMIOLÓGICOS

Este archivo contiene ejemplos prácticos de cómo cargar, explorar y analizar
los datasets del curso de IA en Epidemiología.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# Configuración de visualización
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("=" * 70)
print("EJEMPLOS DE ANÁLISIS DE DATOS EPIDEMIOLÓGICOS")
print("=" * 70)

# ============================================================================
# EJEMPLO 1: CARGAR Y EXPLORAR DATASET DE DENGUE
# ============================================================================

def ejemplo_dengue():
    """Ejemplo de análisis de series temporales de dengue"""
    print("\n📊 EJEMPLO 1: ANÁLISIS DE SERIES TEMPORALES - DENGUE")
    print("-" * 60)
    
    # Cargar datos
    df_dengue = pd.read_csv('01_casos_dengue_2024.csv')
    
    # Convertir fecha a datetime
    df_dengue['fecha'] = pd.to_datetime(df_dengue['fecha'])
    
    # Información básica
    print(f"📈 Dataset de dengue cargado:")
    print(f"   • Registros: {len(df_dengue)}")
    print(f"   • Período: {df_dengue['fecha'].min().date()} a {df_dengue['fecha'].max().date()}")
    print(f"   • Variables: {len(df_dengue.columns)}")
    
    # Estadísticas descriptivas
    print(f"\n📊 Estadísticas descriptivas:")
    print(df_dengue[['casos_confirmados', 'hospitalizados', 'fallecidos']].describe())
    
    # Análisis de tendencia
    print(f"\n📈 Análisis de tendencia:")
    print(f"   • Casos totales: {df_dengue['casos_confirmados'].sum()}")
    print(f"   • Hospitalizaciones totales: {df_dengue['hospitalizados'].sum()}")
    print(f"   • Fallecimientos totales: {df_dengue['fallecidos'].sum()}")
    print(f"   • Letalidad: {(df_dengue['fallecidos'].sum() / df_dengue['casos_confirmados'].sum() * 100):.2f}%")
    
    # Correlación con variables ambientales
    print(f"\n🌡️  Correlaciones con variables ambientales:")
    correlaciones = df_dengue[['casos_confirmados', 'temperatura_promedio', 'precipitacion_mm']].corr()
    print(correlaciones)
    
    return df_dengue

# ============================================================================
# EJEMPLO 2: ANÁLISIS DE PACIENTES COVID-19
# ============================================================================

def ejemplo_covid19():
    """Ejemplo de análisis de datos de pacientes COVID-19"""
    print("\n🦠 EJEMPLO 2: ANÁLISIS DE PACIENTES COVID-19")
    print("-" * 60)
    
    # Cargar datos
    df_covid = pd.read_csv('02_pacientes_covid19.csv')
    
    # Información básica
    print(f"📋 Dataset de COVID-19 cargado:")
    print(f"   • Pacientes: {len(df_covid)}")
    print(f"   • Variables: {len(df_covid.columns)}")
    
    # Distribución por sexo
    print(f"\n👥 Distribución por sexo:")
    distribucion_sexo = df_covid['sexo'].value_counts()
    for sexo, count in distribucion_sexo.items():
        porcentaje = count / len(df_covid) * 100
        print(f"   • {sexo}: {count} pacientes ({porcentaje:.1f}%)")
    
    # Análisis por edad
    print(f"\n🎂 Análisis por edad:")
    print(f"   • Edad promedio: {df_covid['edad'].mean():.1f} años")
    print(f"   • Edad mínima: {df_covid['edad'].min()} años")
    print(f"   • Edad máxima: {df_covid['edad'].max()} años")
    
    # Tasas de resultados
    print(f"\n📊 Tasas de resultados clínicos:")
    tasa_hospitalizacion = df_covid['hospitalizado'].mean() * 100
    tasa_uci = df_covid['uci'].mean() * 100
    tasa_mortalidad = df_covid['fallecido'].mean() * 100
    
    print(f"   • Hospitalización: {tasa_hospitalizacion:.1f}%")
    print(f"   • UCI: {tasa_uci:.1f}%")
    print(f"   • Mortalidad: {tasa_mortalidad:.1f}%")
    
    # Análisis por comorbilidades
    print(f"\n🏥 Análisis por comorbilidades:")
    # Contar pacientes con cada tipo de comorbilidad
    comorbilidades_counts = {}
    for comorb in ['Diabetes', 'Hipertension', 'Obesidad', 'Asma']:
        pacientes_con_comorb = df_covid['comorbilidades'].str.contains(comorb, na=False).sum()
        comorbilidades_counts[comorb] = pacientes_con_comorb
    
    for comorb, count in comorbilidades_counts.items():
        porcentaje = count / len(df_covid) * 100
        print(f"   • {comorb}: {count} pacientes ({porcentaje:.1f}%)")
    
    return df_covid

# ============================================================================
# EJEMPLO 3: ANÁLISIS DE FACTORES DE RIESGO PARA DIABETES
# ============================================================================

def ejemplo_diabetes():
    """Ejemplo de análisis de factores de riesgo para diabetes"""
    print("\n🩺 EJEMPLO 3: FACTORES DE RIESGO PARA DIABETES")
    print("-" * 60)
    
    # Cargar datos
    df_diabetes = pd.read_csv('04_factores_riesgo_diabetes.csv')
    
    # Información básica
    print(f"📋 Dataset de diabetes cargado:")
    print(f"   • Pacientes: {len(df_diabetes)}")
    print(f"   • Con diabetes: {df_diabetes['diabetes_diagnosticada'].sum()}")
    print(f"   • Sin diabetes: {len(df_diabetes) - df_diabetes['diabetes_diagnosticada'].sum()}")
    
    # Comparación entre grupos
    print(f"\n📊 Comparación entre pacientes con y sin diabetes:")
    
    # Separar grupos
    diabeticos = df_diabetes[df_diabetes['diabetes_diagnosticada'] == 1]
    no_diabeticos = df_diabetes[df_diabetes['diabetes_diagnosticada'] == 0]
    
    # Comparar variables numéricas
    variables_comparar = ['edad', 'imc', 'glucosa_ayunas', 'colesterol_total']
    
    for variable in variables_comparar:
        media_diabeticos = diabeticos[variable].mean()
        media_no_diabeticos = no_diabeticos[variable].mean()
        
        print(f"\n   • {variable}:")
        print(f"     - Diabéticos: {media_diabeticos:.1f}")
        print(f"     - No diabéticos: {media_no_diabeticos:.1f}")
        print(f"     - Diferencia: {media_diabeticos - media_no_diabeticos:.1f}")
    
    # Factores de riesgo categóricos
    print(f"\n📈 Factores de riesgo categóricos:")
    
    factores_categoricos = ['diabetes_familiar', 'fumador']
    
    for factor in factores_categoricos:
        # Porcentaje en diabéticos
        pct_diabeticos = diabeticos[factor].mean() * 100
        
        # Porcentaje en no diabéticos
        pct_no_diabeticos = no_diabeticos[factor].mean() * 100
        
        # Odds Ratio aproximado
        odds_ratio = (pct_diabeticos / (100 - pct_diabeticos)) / (pct_no_diabeticos / (100 - pct_no_diabeticos))
        
        print(f"\n   • {factor}:")
        print(f"     - Diabéticos: {pct_diabeticos:.1f}%")
        print(f"     - No diabéticos: {pct_no_diabeticos:.1f}%")
        print(f"     - Odds Ratio aproximado: {odds_ratio:.2f}")
    
    return df_diabetes

# ============================================================================
# EJEMPLO 4: PREPARACIÓN PARA MODELOS DE MACHINE LEARNING
# ============================================================================

def ejemplo_ml_preparacion():
    """Ejemplo de preparación de datos para modelos de ML"""
    print("\n🤖 EJEMPLO 4: PREPARACIÓN PARA MACHINE LEARNING")
    print("-" * 60)
    
    # Cargar datos de predicción de hospitalización
    df_hospitalizacion = pd.read_csv('05_prediccion_hospitalizacion.csv')
    
    print(f"📋 Dataset para predicción de hospitalización cargado:")
    print(f"   • Registros: {len(df_hospitalizacion)}")
    print(f"   • Hospitalizados: {df_hospitalizacion['hospitalizado'].sum()}")
    print(f"   • No hospitalizados: {len(df_hospitalizacion) - df_hospitalizacion['hospitalizado'].sum()}")
    
    # Verificar balance de clases
    print(f"\n⚖️  Balance de clases:")
    pct_hospitalizados = df_hospitalizacion['hospitalizado'].mean() * 100
    print(f"   • Hospitalizados: {pct_hospitalizados:.1f}%")
    print(f"   • No hospitalizados: {100 - pct_hospitalizados:.1f}%")
    
    # Separar características y variable objetivo
    X = df_hospitalizacion.drop('hospitalizado', axis=1)
    y = df_hospitalizacion['hospitalizado']
    
    print(f"\n🔢 Dimensiones de los datos:")
    print(f"   • Características (X): {X.shape}")
    print(f"   • Variable objetivo (y): {y.shape}")
    
    # Estadísticas por clase
    print(f"\n📊 Estadísticas por clase (hospitalizado vs no hospitalizado):")
    
    hospitalizados = df_hospitalizacion[df_hospitalizacion['hospitalizado'] == 1]
    no_hospitalizados = df_hospitalizacion[df_hospitalizacion['hospitalizado'] == 0]
    
    variables_importantes = ['edad', 'comorbilidades_count', 'oxigeno_saturacion']
    
    for variable in variables_importantes:
        media_hosp = hospitalizados[variable].mean()
        media_no_hosp = no_hospitalizados[variable].mean()
        
        print(f"\n   • {variable}:")
        print(f"     - Hospitalizados: {media_hosp:.1f}")
        print(f"     - No hospitalizados: {media_no_hosp:.1f}")
        print(f"     - Diferencia: {media_hosp - media_no_hosp:.1f}")
    
    # Matriz de correlación
    print(f"\n📈 Matriz de correlación (primeras 5 variables):")
    variables_corr = ['edad', 'comorbilidades_count', 'severidad_sintomas', 'oxigeno_saturacion', 'hospitalizado']
    correlaciones = df_hospitalizacion[variables_corr].corr()
    print(correlaciones)
    
    return df_hospitalizacion, X, y

# ============================================================================
# EJEMPLO 5: VISUALIZACIÓN BÁSICA
# ============================================================================

def ejemplo_visualizacion():
    """Ejemplo de visualización de datos epidemiológicos"""
    print("\n📊 EJEMPLO 5: VISUALIZACIÓN DE DATOS")
    print("-" * 60)
    
    # Cargar datos de dengue para visualización
    df_dengue = pd.read_csv('01_casos_dengue_2024.csv')
    df_dengue['fecha'] = pd.to_datetime(df_dengue['fecha'])
    
    print("Gráficos disponibles:")
    print("1. Evolución temporal de casos de dengue")
    print("2. Distribución de edades en COVID-19")
    print("3. Factores de riesgo para diabetes")
    
    # Crear figura con subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Serie temporal de casos de dengue
    axes[0, 0].plot(df_dengue['fecha'], df_dengue['casos_confirmados'], 
                   color='red', linewidth=2)
    axes[0, 0].set_title('Evolución de casos de dengue (2024)')
    axes[0, 0].set_xlabel('Fecha')
    axes[0, 0].set_ylabel('Casos confirmados')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # 2. Correlación entre temperatura y casos
    axes[0, 1].scatter(df_dengue['temperatura_promedio'], 
                      df_dengue['casos_confirmados'],
                      alpha=0.6, color='orange')
    axes[0, 1].set_title('Correlación: Temperatura vs Casos')
    axes[0, 1].set_xlabel('Temperatura promedio (°C)')
    axes[0, 1].set_ylabel('Casos confirmados')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Cargar datos de COVID-19 para más visualizaciones
    df_covid = pd.read_csv('02_pacientes_covid19.csv')
    
    # 3. Distribución de edades
    axes[1, 0].hist(df_covid['edad'], bins=20, 
                   color='blue', alpha=0.7, edgecolor='black')
    axes[1, 0].set_title('Distribución de edades (COVID-19)')
    axes[1, 0].set_xlabel('Edad (años)')
    axes[1, 0].set_ylabel('Frecuencia')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Boxplot de saturación de oxígeno por resultado
    data_boxplot = []
    labels_boxplot = []
    
    for resultado in [0, 1]:  # 0=No fallecido, 1=Fallecido
        data = df_covid[df_covid['fallecido'] == resultado]['oxigeno_saturacion']
        data_boxplot.append(data)
        labels_boxplot.append('Vivo' if resultado == 0 else 'Fallecido')
    
    axes[1, 1].boxplot(data_boxplot, labels=labels_boxplot)
    axes[1, 1].set_title('Saturación de O2 por resultado (COVID-19)')
    axes[1, 1].set_ylabel('Saturación de oxígeno (%)')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Guardar figura
    plt.savefig('ejemplo_visualizacion.png', dpi=150, bbox_inches='tight')
    print(f"\n✅ Gráficos guardados en 'ejemplo_visualizacion.png'")
    
    plt.show()
    
    return fig

# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """Función principal que ejecuta todos los ejemplos"""
    print("\n" + "=" * 70)
    print("INICIANDO EJEMPLOS DE ANÁLISIS EPIDEMIOLÓGICO")
    print("=" * 70)
    
    try:
        # Ejecutar ejemplos
        print("\n🚀 Ejecutando ejemplos...")
        
        # Ejemplo 1: Dengue
        df_dengue = ejemplo_dengue()
        
        # Ejemplo 2: COVID-19
        df_covid = ejemplo_covid19()
        
        # Ejemplo 3: Diabetes
        df_diabetes = ejemplo_diabetes()
        
        # Ejemplo 4: ML
        df_hospitalizacion, X, y = ejemplo_ml_preparacion()
        
        # Ejemplo 5: Visualización
        print("\n🎨 Generando visualizaciones...")
        fig = ejemplo_visualizacion()
        
        print("\n" + "=" * 70)
        print("✅ TODOS LOS EJEMPLOS COMPLETADOS EXITOSAMENTE")
        print("=" * 70)
        
        print("\n📁 Resumen de datasets cargados:")
        print(f"   • Dengue: {len(df_dengue)} registros")
        print(f"   • COVID-19: {len(df_covid)} pacientes")
        print(f"   • Diabetes: {len(df_diabetes)} pacientes")
        print(f"   • Hospitalización: {len(df_hospitalizacion)} registros")
        
        print("\n🎯 Próximos pasos sugeridos:")
        print("   1. Explorar outliers y valores faltantes")
        print("   2. Realizar análisis estadístico inferencial")
        print("   3. Implementar modelos predictivos")
        print("   4. Validar resultados con técnicas de ML")
        print("   5. Interpretar hallazgos en contexto epidemiológico")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: No se encontró el archivo {e.filename}")
        print("   Asegúrate de que los datasets estén en la misma carpeta")
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")
        print("   Revisa la estructura de los archivos CSV")
    
    print("\n" + "=" * 70)
    print("🎓 RECURSOS ADICIONALES")
    print("=" * 70)
    print("\nDocumentación disponible:")
    print("   • README_DATASETS.txt - Descripción completa de datasets")
    print("   • variables_definiciones.txt - Definiciones epidemiológicas")
    print("\nMódulos del curso relacionados:")
    print("   • Módulo 3: Análisis Exploratorio de Datos")
    print("   • Módulo 4: Probabilidad y Estadística Aplicada")
    print("   • Módulo 8: Regresión Lineal y Logística")
    print("   • Módulo 9: Árboles de Decisión")
    print("   • Módulo 10: Random Forest y Métodos Ensemble")

# ============================================================================
# EJECUCIÓN
# ============================================================================

if __name__ == "__main__":
    main()