# Modulo 10: Random Forest y Metodos Ensemble

## Objetivo del Modulo
Dominar tecnicas ensemble avanzadas, particularmente Random Forest, para mejorar la precision y robustez de modelos predictivos en epidemiologia, abordando problemas de overfitting y capturando relaciones complejas en datos de salud.

---

## EXPLICACION DEL MODULO

### ¿Que son los metodos ensemble y por que son poderosos en epidemiologia?

**DEFINICION:**
Los metodos ensemble combinan multiples modelos simples para crear un modelo
mas robusto y preciso. Es como tener un comite de expertos en lugar de uno solo.

**ANALOGIA MEDICA:**
En lugar de confiar en el diagnostico de un solo medico (arbol de decision),
consultamos a un comite de medicos (Random Forest) y tomamos la decision mayoritaria.

**PRINCIPALES METODOS ENSEMBLE:**

1. **RANDOM FOREST**: "Bosque" de arboles de decision
   - **Como funciona**: Entrena muchos arboles con diferentes subconjuntos de datos
   - **Ventaja**: Reduce overfitting y mejora precision
   - **Aplicacion**: Prediccion de brotes, diagnostico de enfermedades

2. **GRADIENT BOOSTING**: Arboles que aprenden de errores anteriores
   - **Como funciona**: Cada nuevo arbol corrige errores del anterior
   - **Ventaja**: Muy preciso, buen manejo de datos complejos
   - **Aplicacion**: Prediccion de riesgo individual, modelos pronosticos

3. **VOTING ENSEMBLE**: Combinacion de diferentes tipos de modelos
   - **Como funciona**: Cada modelo vota, se toma decision mayoritaria
   - **Ventaja**: Combina fortalezas de diferentes algoritmos
   - **Aplicacion**: Sistemas de alerta temprana integrados

**¿POR QUE USAR ENSEMBLE EN EPIDEMIOLOGIA?**

| Problema | Solucion con Ensemble |
|----------|----------------------|
| **Overfitting** (modelo muy especifico) | Random Forest promedia muchos arboles |
| **Incertidumbre** en predicciones | Voting ensemble considera multiples perspectivas |
| **Datos incompletos** o ruidosos | Gradient boosting aprende patrones robustos |
| **Necesidad de interpretabilidad** | Feature importance muestra variables clave |

**EJEMPLO REAL: Prediccion de hospitalizaciones por COVID-19**
- **Arbol individual**: 85% precision
- **Random Forest (100 arboles)**: 92% precision
- **Mejora**: +7% precision, mas estable, menos sobreajuste

---

## 10.1 Fundamentos de Metodos Ensemble en Epidemiologia

### Ventajas de Random Forest en Analisis de Salud

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score, roc_curve
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import plot_tree
import warnings
warnings.filterwarnings('ignore')

print("RANDOM FOREST Y METODOS ENSEMBLE EN EPIDEMIOLOGIA")
print("=" * 70)

# EXPLICACION: Importamos librerias para metodos ensemble
# - sklearn.ensemble: Implementacion de Random Forest, Gradient Boosting, etc.
# - Voting/Stacking: Para combinar diferentes tipos de modelos
# - GridSearchCV: Para encontrar mejores hiperparametros
# - Feature importance: Para entender que variables son mas importantes

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("Librerias cargadas para metodos ensemble avanzados")
print("Listo para crear modelos predictivos robustos para salud publica")
```

---

## 10.2 Sistema de Prediccion con Random Forest

### Implementacion de Random Forest para Clasificacion Epidemiologica

```python
class SistemaRandomForestEpidemiologico:
    """
    Sistema completo para prediccion epidemiologica usando Random Forest
    
    Caracteristicas:
    1. Random Forest para clasificacion y regresion
    2. Optimizacion de hiperparametros
    3. Analisis de importancia de variables
    4. Ensembles avanzados
    """
    
    def __init__(self):
        self.modelos = {}
        self.resultados = {}
        self.importancia_variables = {}
        self.datos = None
        
    def cargar_datos_prediccion(self, n_muestras=3000):
        """
        Carga dataset para prediccion con variables complejas
        
        Parametros:
        -----------
        n_muestras : int
            Numero de muestras a generar
        """
        print(f"\nGENERANDO DATASET PARA PREDICCION CON RANDOM FOREST ({n_muestras} muestras)")
        print("-" * 70)
        
        np.random.seed(42)
        
        # Variables demograficas y de estilo de vida
        datos = {
            'id': range(n_muestras),
            'edad': np.random.normal(50, 15, n_muestras).clip(18, 90),
            'sexo': np.random.choice(['M', 'F'], n_muestras, p=[0.48, 0.52]),
            'imc': np.random.normal(26, 4, n_muestras).clip(18, 40),
            'fumador_anos': np.random.exponential(10, n_muestras).clip(0, 40),
            'consumo_alcohol': np.random.exponential(5, n_muestras).clip(0, 30),
            'actividad_fisica': np.random.uniform(0, 10, n_muestras),
            'horas_sueno': np.random.normal(7, 1.5, n_muestras).clip(4, 12),
            'estres_percibido': np.random.uniform(0, 10, n_muestras)
        }
        
        # Variables medicas y comorbilidades
        datos['presion_sistolica'] = np.random.normal(130, 20, n_muestras).clip(90, 180)
        datos['presion_diastolica'] = np.random.normal(80, 12, n_muestras).clip(60, 120)
        datos['colesterol_total'] = np.random.normal(200, 40, n_muestras).clip(120, 300)
        datos['hdl_colesterol'] = np.random.normal(50, 15, n_muestras).clip(20, 100)
        datos['ldl_colesterol'] = datos['colesterol_total'] - datos['hdl_colesterol'] - np.random.normal(50, 10, n_muestras)
        datos['trigliceridos'] = np.random.lognormal(4.8, 0.3, n_muestras).clip(50, 400)
        datos['glucosa_ayunas'] = np.random.normal(95, 20, n_muestras).clip(70, 200)
        datos['hemoglobina_glicada'] = np.random.normal(5.5, 1.0, n_muestras).clip(4.0, 12.0)
        
        # Variables categoricas de comorbilidades
        datos['hipertension'] = (datos['presion_sistolica'] > 140) | (datos['presion_diastolica'] > 90)
        datos['hipertension'] = datos['hipertension'].astype(int)
        
        datos['diabetes'] = (datos['glucosa_ayunas'] > 126) | (datos['hemoglobina_glicada'] > 6.5)
        datos['diabetes'] = datos['diabetes'].astype(int)
        
        datos['dislipidemia'] = (datos['ldl_colesterol'] > 160) | (datos['trigliceridos'] > 150)
        datos['dislipidemia'] = datos['dislipidemia'].astype(int)
        
        datos['obesidad'] = (datos['imc'] > 30).astype(int)
        
        # Variables de exposicion y comportamiento
        datos['exposicion_contagio'] = np.random.uniform(0, 10, n_muestras)  # Indice de exposicion
        datos['uso_mascarilla'] = np.random.binomial(1, 0.7, n_muestras)
        datos['lavado_manos'] = np.random.uniform(0, 10, n_muestras)
        datos['distanciamiento'] = np.random.uniform(0, 10, n_muestras)
        datos['vacunado'] = np.random.binomial(1, 0.75, n_muestras)
        
        # Variables ambientales y temporales
        datos['temperatura_ambiente'] = np.random.normal(22, 5, n_muestras).clip(10, 35)
        datos['humedad_relativa'] = np.random.normal(60, 15, n_muestras).clip(30, 90)
        datos['contaminacion_aire'] = np.random.lognormal(2.5, 0.5, n_muestras).clip(10, 200)
        datos['dia_semana'] = np.random.randint(0, 7, n_muestras)  # 0=Lunes, 6=Domingo
        datos['estacion'] = np.random.choice(['Invierno', 'Primavera', 'Verano', 'Otono'], n_muestras)
        
        # Variable objetivo 1: Riesgo de contagio (binario)
        # Modelo complejo con interacciones no lineales
        riesgo_base = np.zeros(n_muestras)
        
        # Factores de riesgo individuales
        riesgo_base += datos['edad'] / 10 * 0.1
        riesgo_base += datos['imc'] / 5 * 0.05
        riesgo_base += datos['fumador_anos'] * 0.02
        riesgo_base += (datos['consumo_alcohol'] > 10) * 0.3
        riesgo_base -= datos['actividad_fisica'] * 0.05
        riesgo_base += datos['estres_percibido'] * 0.08
        
        # Comorbilidades
        riesgo_base += datos['hipertension'] * 0.4
        riesgo_base += datos['diabetes'] * 0.6
        riesgo_base += datos['dislipidemia'] * 0.2
        riesgo_base += datos['obesidad'] * 0.5
        
        # Comportamiento preventivo (efecto protector)
        riesgo_base -= datos['uso_mascarilla'] * 0.3
        riesgo_base -= datos['lavado_manos'] * 0.05
        riesgo_base -= datos['distanciamiento'] * 0.06
        riesgo_base -= datos['vacunado'] * 0.8
        
        # Exposicion
        riesgo_base += datos['exposicion_contagio'] * 0.15
        
        # Factores ambientales
        riesgo_base += (datos['temperatura_ambiente'] < 15) * 0.2
        riesgo_base += (datos['humedad_relativa'] < 40) * 0.1
        riesgo_base += datos['contaminacion_aire'] / 50 * 0.1
        
        # Interacciones complejas
        riesgo_base += datos['edad'] * datos['diabetes'] * 0.01
        riesgo_base += datos['imc'] * datos['actividad_fisica'] * -0.005
        riesgo_base += datos['exposicion_contagio'] * (1 - datos['uso_mascarilla']) * 0.2
        
        # Ruido aleatorio
        riesgo_base += np.random.normal(0, 0.5, n_muestras)
        
        # Convertir a probabilidad usando sigmoide
        probabilidad_contagio = 1 / (1 + np.exp(-riesgo_base))
        
        # Generar variable binaria
        contagio = np.random.binomial(1, probabilidad_contagio)
        datos['contagio'] = contagio
        
        # Variable objetivo 2: Severidad del caso (multiclase)
        # Solo para los que se contagiaron
        severidad = np.zeros(n_muestras, dtype=int)  # 0=No contagio, 1=Leve, 2=Moderado, 3=Grave
        
        for i in range(n_muestras):
            if contagio[i] == 1:
                # Factores que influyen en severidad
                score_severidad = 0
                score_severidad += datos['edad'][i] / 10 * 0.2
                score_severidad += datos['imc'][i] / 5 * 0.1
                score_severidad += datos['diabetes'][i] * 0.8
                score_severidad += datos['hipertension'][i] * 0.5
                score_severidad += datos['obesidad'][i] * 0.6
                score_severidad -= datos['vacunado'][i] * 0.7
                score_severidad += np.random.normal(0, 0.3)
                
                # Asignar categoria de severidad
                if score_severidad < -0.5:
                    severidad[i] = 1  # Leve
                elif score_severidad < 0.5:
                    severidad[i] = 2  # Moderado
                else:
                    severidad[i] = 3  # Grave
            else:
                severidad[i] = 0  # No contagio
        
        datos['severidad'] = severidad
        
        # Variable objetivo 3: Dias de recuperacion (regresion)
        # Solo para los que se contagiaron
        dias_recuperacion = np.zeros(n_muestras)
        
        for i in range(n_muestras):
            if contagio[i] == 1:
                # Base segun severidad
                if severidad[i] == 1:
                    base = 7
                elif severidad[i] == 2:
                    base = 14
                else:  # severidad 3
                    base = 21
                
                # Modificadores
                modificador = 0
                modificador += (datos['edad'][i] - 50) / 10 * 2
                modificador += datos['diabetes'][i] * 3
                modificador += datos['obesidad'][i] * 2
                modificador -= datos['vacunado'][i] * 4
                modificador += np.random.normal(0, 2)
                
                dias_recuperacion[i] = max(3, base + modificador)
            else:
                dias_recuperacion[i] = 0
        
        datos['dias_recuperacion'] = dias_recuperacion
        
        # Crear DataFrame
        df = pd.DataFrame(datos)
        
        # Variables adicionales derivadas
        df['edad_categoria'] = pd.cut(df['edad'], 
                                     bins=[18, 30, 45, 60, 75, 90],
                                     labels=['18-30', '31-45', '46-60', '61-75', '76-90'])
        
        df['imc_categoria'] = pd.cut(df['imc'],
                                    bins=[0, 18.5, 25, 30, 35, 40],
                                    labels=['Bajo', 'Normal', 'Sobrepeso', 'Obesidad I', 'Obesidad II'])
        
        df['riesgo_cardiovascular'] = df.apply(lambda row: self._calcular_riesgo_cardiovascular(row), axis=1)
        
        print(f"Dataset creado: {len(df)} muestras, {len(df.columns)} variables")
        print(f"\nDISTRIBUCION DE VARIABLES OBJETIVO:")
        print(f"  * Contagio: {df['contagio'].sum()} casos ({df['contagio'].mean()*100:.1f}%)")
        
        severidad_dist = df[df['contagio'] == 1]['severidad'].value_counts().sort_index()
        for sev, count in severidad_dist.items():
            porcentaje = count / df['contagio'].sum() * 100
            severidad_nombre = {1: 'Leve', 2: 'Moderado', 3: 'Grave'}
            print(f"  * Severidad {severidad_nombre[sev]}: {count} casos ({porcentaje:.1f}%)")
        
        dias_promedio = df[df['contagio'] == 1]['dias_recuperacion'].mean()
        print(f"  * Dias recuperacion promedio: {dias_promedio:.1f} dias")
        
        self.datos = df
        return df
    
    def _calcular_riesgo_cardiovascular(self, row):
        """Calcula riesgo cardiovascular simplificado"""
        score = 0
        
        # Edad
        if row['edad'] > 65:
            score += 3
        elif row['edad'] > 55:
            score += 2
        elif row['edad'] > 45:
            score += 1
        
        # Sexo (hombres mayor riesgo)
        if row['sexo'] == 'M':
            score += 1
        
        # Comorbilidades
        score += row['hipertension'] * 2
        score += row['diabetes'] * 2
        score += row['dislipidemia'] * 1
        score += row['obesidad'] * 1
        
        # Habitos
        if row['fumador_anos'] > 10:
            score += 2
        elif row['fumador_anos'] > 0:
            score += 1
        
        if row['consumo_alcohol'] > 20:
            score += 1
        
        # Clasificar riesgo
        if score >= 6:
            return 'Alto'
        elif score >= 4:
            return 'Moderado'
        else:
            return 'Bajo'
    
    def preparar_datos_random_forest(self, problema='clasificacion'):
        """
        Prepara datos para Random Forest segun el tipo de problema
        
        Parametros:
        -----------
        problema : str
            'clasificacion' o 'regresion'
        """
        if self.datos is None:
            print("Primero debe cargar los datos")
            return None
        
        df = self.datos.copy()
        
        # Variables predictoras
        features_numericas = [
            'edad', 'imc', 'fumador_anos', 'consumo_alcohol', 'actividad_fisica',
            'horas_sueno', 'estres_percibido', 'presion_sistolica', 'presion_diastolica',
            'colesterol_total', 'hdl_colesterol', 'ldl_colesterol', 'trigliceridos',
            'glucosa_ayunas', 'hemoglobina_glicada', 'exposicion_contagio',
            'lavado_manos', 'distanciamiento', 'temperatura_ambiente',
            'humedad_relativa', 'contaminacion_aire'
        ]
        
        features_categoricas = [
            'sexo', 'hipertension', 'diabetes', 'dislipidemia', 'obesidad',
            'uso_mascarilla', 'vacunado', 'dia_semana', 'estacion'
        ]
        
        features = features_numericas + features_categoricas
        
        # Variable objetivo segun problema
        if problema == 'clasificacion':
            target = 'contagio'  # Binario
            target_name = 'Contagio (0=No, 1=Si)'
        elif problema == 'severidad':
            target = 'severidad'  # Multiclase
            target_name = 'Severidad (0-3)'
        elif problema == 'regresion':
            target = 'dias_recuperacion'  # Continua
            target_name = 'Dias de recuperacion'
