# Modulo 16: Implementacion Completa del Proyecto Final

## Objetivo del Modulo
Implementar y ejecutar el proyecto final completo, integrando todas las fases: desde la generacion de datos hasta la evaluacion de intervenciones, incluyendo visualizaciones avanzadas, reportes ejecutivos y recomendaciones para la toma de decisiones en salud publica.

---

## 16.1 Ejecucion Completa del Sistema Epidemiologico

### Script Principal del Proyecto Final

```python
"""
PROYECTO FINAL COMPLETO: SIMULACION Y PREDICCION DE EPIDEMIA ERE-2026

Autor: Estudiante de Epidemiologia Computacional
Fecha: Marzo 2026
Version: 1.0

DESCRIPCION:
------------
Este script implementa un sistema completo para la simulacion,
prediccion y control de una epidemia de enfermedad respiratoria
emergente (ERE-2026) en una ciudad de 1,000,000 habitantes.

El sistema integra:
1. Modelado matematico de la propagacion
2. Analisis de datos epidemiologicos
3. Machine Learning para prediccion
4. Evaluacion de intervenciones
5. Generacion de reportes ejecutivos
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.integrate import odeint
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (accuracy_score, roc_auc_score, mean_squared_error,
                           classification_report, confusion_matrix)
import tensorflow as tf
from tensorflow import keras
import networkx as nx
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("PROYECTO FINAL: SISTEMA COMPLETO DE SIMULACION EPIDEMIOLOGICA")
print("=" * 80)
print("ENFERMEDAD: ERE-2026 (Enfermedad Respiratoria Emergente)")
print("UBICACION: Ciudad Metropolitana (1,000,000 habitantes)")
print("PERIODO: Enero - Junio 2026 (180 dias)")
print("OBJETIVO: Modelar, predecir y controlar el brote")
print("=" * 80)

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
```

---

## 16.2 Clase Principal del Sistema Completo

```python
class SistemaEpidemiologicoEjecutivo:
    """
    Sistema ejecutivo completo para gestion de epidemias
    
    Esta clase integra todas las funcionalidades desarrolladas
    en los modulos anteriores y las aplica a un caso real.
    """
    
    def __init__(self):
        """Inicializa el sistema con parametros por defecto"""
        self.parametros = self._definir_parametros_epidemia()
        self.datos = {}
        self.modelos = {}
        self.resultados = {}
        self.reportes = {}
        
        print("\n✅ SISTEMA INICIALIZADO")
        print(f"Enfermedad: {self.parametros['nombre_epidemia']}")
        print(f"R0 estimado: {self.parametros['R0']}")
        print(f"Poblacion: {self.parametros['poblacion_total']:,}")
        print(f"Periodo de simulacion: {self.parametros['dias_simulacion']} dias")
    
    def _definir_parametros_epidemia(self):
        """
        Define los parametros epidemiologicos de ERE-2026
        
        EXPLICACION:
        ------------
        Basado en literatura cientifica de enfermedades respiratorias similares
        (COVID-19, influenza pandemica), definimos parametros realistas:
        
        - R0: Numero reproductivo basico (2.5-3.0 para enfermedades respiratorias)
        - Periodo de latencia: Tiempo entre infeccion y contagiosidad
        - Periodo infeccioso: Duracion de la contagiosidad
        - Tasa de hospitalizacion: Proporcion que requiere hospitalizacion
        - Tasa de mortalidad: Proporcion de casos que fallecen
        
        Estos parametros se ajustaran segun los datos simulados.
        """
        return {
            'nombre_epidemia': 'ERE-2026',
            'poblacion_total': 1000000,
            'dias_simulacion': 180,
            'R0': 2.8,                    # Numero reproductivo basico
            'periodo_latencia': 3,        # Dias entre infeccion y contagiosidad
            'periodo_infeccioso': 7,      # Dias que una persona es contagiosa
            'tasa_hospitalizacion': 0.15, # 15% de casos requieren hospitalizacion
            'tasa_mortalidad': 0.02,      # 2% de casos fallecen
            'tasa_asintomaticos': 0.40,   # 40% de casos son asintomaticos
            'seed': 42                    # Semilla para reproducibilidad
        }
    
    def ejecutar_sistema_completo(self):
        """
        Ejecuta todas las fases del sistema epidemiologico
        
        EXPLICACION:
        ------------
        Este metodo orquesta la ejecucion completa del proyecto,
        llamando a cada fase en secuencia y almacenando los resultados.
        
        Fases:
        1. Generacion de datos
        2. Modelado de propagacion
        3. Prediccion con ML
        4. Evaluacion de intervenciones
        5. Generacion de reportes
        """
        print("\n" + "="*80)
        print("INICIANDO EJECUCION COMPLETA DEL SISTEMA")
        print("="*80)
        
        inicio_total = datetime.now()
        
        # FASE 1: Generacion de datos
        print("\n📊 FASE 1: GENERACION DE DATOS EPIDEMIOLOGICOS")
        print("-" * 60)
        inicio_fase1 = datetime.now()
        
        self.fase_1_generacion_datos()
        tiempo_fase1 = (datetime.now() - inicio_fase1).total_seconds()
        print(f"✅ Fase 1 completada en {tiempo_fase1:.1f} segundos")
        
        # FASE 2: Modelado de propagacion
        print("\n📈 FASE 2: MODELADO DE PROPAGACION (SEIR)")
        print("-" * 60)
        inicio_fase2 = datetime.now()
        
        self.fase_2_modelado_propagacion()
        tiempo_fase2 = (datetime.now() - inicio_fase2).total_seconds()
        print(f"✅ Fase 2 completada en {tiempo_fase2:.1f} segundos")
        
        # FASE 3: Prediccion con Machine Learning
        print("\n🤖 FASE 3: PREDICCION CON MACHINE LEARNING")
        print("-" * 60)
        inicio_fase3 = datetime.now()
        
        self.fase_3_prediccion_ml()
        tiempo_fase3 = (datetime.now() - inicio_fase3).total_seconds()
        print(f"✅ Fase 3 completada en {tiempo_fase3:.1f} segundos")
        
        # FASE 4: Evaluacion de intervenciones
        print("\n🛡️ FASE 4: EVALUACION DE INTERVENCIONES")
        print("-" * 60)
        inicio_fase4 = datetime.now()
        
        self.fase_4_evaluacion_intervenciones()
        tiempo_fase4 = (datetime.now() - inicio_fase4).total_seconds()
        print(f"✅ Fase 4 completada en {tiempo_fase4:.1f} segundos")
        
        # FASE 5: Generacion de reportes
        print("\n📋 FASE 5: GENERACION DE REPORTES EJECUTIVOS")
        print("-" * 60)
        inicio_fase5 = datetime.now()
        
        self.fase_5_generacion_reportes()
        tiempo_fase5 = (datetime.now() - inicio_fase5).total_seconds()
        print(f"✅ Fase 5 completada en {tiempo_fase5:.1f} segundos")
        
        # Resumen de ejecucion
        tiempo_total = (datetime.now() - inicio_total).total_seconds()
        
        print("\n" + "="*80)
        print("✅ EJECUCION COMPLETA FINALIZADA")
        print("="*80)
        print(f"Tiempo total de ejecucion: {tiempo_total:.1f} segundos")
        print(f"Datos generados: {len(self.datos)} conjuntos")
        print(f"Modelos entrenados: {len(self.modelos)}")
        print(f"Resultados almacenados: {len(self.resultados)}")
        print(f"Reportes generados: {len(self.reportes)}")
        print("="*80)
        
        return self.resultados
    
    def fase_1_generacion_datos(self):
        """Fase 1: Genera todos los datos necesarios para el analisis"""
        print("Generando datos demograficos...")
        self._generar_datos_demograficos()
        
        print("Generando variables ambientales...")
        self._generar_variables_ambientales()
        
        print("Generando red de contactos...")
        self._generar_red_contactos()
        
        print("Generando datos de brote inicial...")
        self._generar_brote_inicial()
        
        # Consolidar todos los datos
        self._consolidar_datos()
        
        print(f"\n📊 DATOS GENERADOS:")
        print(f"  • Poblacion: {len(self.datos['demograficos']):,} personas")
        print(f"  • Periodo: {len(self.datos['ambientales'])} dias")
        print(f"  • Red de contactos: {self.datos['red_contactos'].number_of_nodes():,} nodos, "
              f"{self.datos['red_contactos'].number_of_edges():,} conexiones")
        print(f"  • Casos iniciales: {self.datos['brote_inicial']['casos_iniciales']}")
    
    def _generar_datos_demograficos(self, n_muestras=10000):
        """Genera datos demograficos de la poblacion"""
        np.random.seed(self.parametros['seed'])
        
        # Distribucion de edad (realista para ciudad latinoamericana)
        edades = np.random.gamma(shape=12, scale=3.5, size=n_muestras).clip(0, 100)
        
        datos = {
            'id': range(n_muestras),
            'edad': edades,
            'sexo': np.random.choice(['M', 'F'], n_muestras, p=[0.48, 0.52]),
            'zona': np.random.choice(['Norte', 'Sur', 'Este', 'Oeste', 'Centro'], n_muestras),
            'ingreso': np.random.lognormal(8.0, 0.7, n_muestras).clip(300, 5000),
            'educacion': np.random.choice(['Basica', 'Media', 'Superior'], n_muestras,
                                         p=[0.4, 0.4, 0.2])
        }
        
        # Variables de salud (correlacionadas con edad)
        datos['imc'] = np.random.normal(26, 4, n_muestras).clip(16, 40)
        datos['fumador'] = (np.random.random(n_muestras) < 0.22).astype(int)
        
        # Comorbilidades (probabilidad aumenta con edad)
        prob_base = 1 / (1 + np.exp(-(edades - 50) / 10))
        datos['diabetes'] = (np.random.random(n_muestras) < prob_base * 0.8).astype(int)
        datos['hipertension'] = (np.random.random(n_muestras) < prob_base * 0.6).astype(int)
        datos['obesidad'] = (datos['imc'] > 30).astype(int)
        
        # Acceso a salud (correlacionado con ingreso)
        prob_acceso = 1 / (1 + np.exp(-(datos['ingreso'] - 1000) / 300))
        datos['acceso_salud'] = (np.random.random(n_muestras) < prob_acceso).astype(int)
        
        # Crear DataFrame
        df = pd.DataFrame(datos)
        
        # Calcular score de riesgo
        df['score_riesgo'] = self._calcular_score_riesgo(df)
        
        self.datos['demograficos'] = df
        return df
    
    def _calcular_score_riesgo(self, df):
        """Calcula score de riesgo individual"""
        score = np.zeros(len(df))
        
        # Edad (efecto no lineal)
        score += np.where(df['edad'] > 60, 3.0, 0)
        score += np.where(df['edad'] > 40, 1.5, 0)
        
        # Comorbilidades
        score += df['diabetes'] * 2.0
        score += df['hipertension'] * 1.5
        score += df['obesidad'] * 1.8
        
        # Factores de comportamiento
        score += df['fumador'] * 1.2
        
        # Acceso a salud (efecto protector)
        score -= df['acceso_salud'] * 0.8
        
        # Normalizar
        score = (score - score.min()) / (score.max() - score.min())
        
        return score
    
    def _generar_variables_ambientales(self, n_dias=180):
        """Genera variables ambientales para el periodo de simulacion"""
        t = np.arange(n_dias)
        
        # Temperatura (estacionalidad)
        temperatura = 22 + 8 * np.sin(2 * np.pi * t / 365 - np.pi/2)
        
        # Humedad
        humedad = 65 + 15 * np.cos(2 * np.pi * t / 180)
        
        # Contaminacion (mayor en invierno)
        contaminacion = 30 + 20 * np.sin(2 * np.pi * t / 365 + np.pi/2)
        
        # Precipitacion (aleatoria con estacionalidad)
        base_lluvia = 0.5 + 0.3 * np.sin(2 * np.pi * t / 365)
        precipitacion = np.random.exponential(base_lluvia)
        
        # Crear DataFrame
        fechas = pd.date_range(start='2026-01-01', periods=n_dias, freq='D')
        
        df = pd.DataFrame({
            'fecha': fechas,
            'temperatura': temperatura,
            'humedad': humedad,
            'contaminacion': contaminacion,
            'precipitacion': precipitacion,
            'dia_semana': fechas.dayofweek,
            'mes': fechas.month
        })
        
        # Calcular efecto ambiental en transmision
        df['factor_transmision'] = self._calcular_factor_transmision(df)
        
        self.datos['ambientales'] = df
        return df
    
    def _calcular_factor_transmision(self, df):
        """Calcula como las condiciones ambientales afectan la transmision"""
        # Temperatura optima para virus respiratorios: 5-15°C
        temp_optima = 10
        temp_effect = np.exp(-0.1 * (df['temperatura'] - temp_optima)**2)
        
        # Humedad baja favorece transmision
        humedad_effect = 2 - df['humedad'] / 50
        humedad_effect = np.clip(humedad_effect, 0.5, 2.0)
        
        # Contaminacion aumenta susceptibilidad
        contaminacion_effect = 1 + df['contaminacion'] / 100
        
        # Combinar efectos
        factor = temp_effect * humedad_effect * contaminacion_effect
        
        # Normalizar alrededor de 1
        factor = factor / factor.mean()
        
        return factor
    
    def _generar_red_contactos(self):
        """Genera una red de contactos social realista"""
        df = self.datos['demograficos']
        n_personas = len(df)
        
        G = nx.Graph()
        
        # Agregar nodos con atributos
        for idx, row in df.iterrows():
            G.add_node(idx, **row.to_dict())
        
        # 1. Familias (grupos de 2-5 personas)
        familias = []
        personas_restantes = set(range(n_personas))
        
        while len(personas_restantes) > 100:
            tamano = np.random.choice([2, 3, 4, 5], p=[0.2, 0.4, 0.3, 0.1])
            if tamano > len(personas_restantes):
                break
            
            miembros = np.random.choice(list(personas_restantes), tamano, replace=False)
            familias.append(miembros)
            
            # Conectar todos entre si
            for i in range(tamano):
                for j in range(i+1, tamano):
                    G.add_edge(miembros[i], miembros[j], tipo='familia', peso=2.0)
            
            personas_restantes -= set(miembros)
        
        # 2. Trabajos (por zona)
        for zona in df['zona'].unique():
