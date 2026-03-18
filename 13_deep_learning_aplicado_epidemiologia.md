# Modulo 13: Deep Learning aplicado a Epidemiologia

## Objetivo del Modulo
Aplicar tecnicas avanzadas de Deep Learning para prediccion de brotes, clasificacion de imagenes medicas, procesamiento de lenguaje natural en informes clinicos y desarrollo de sistemas de alerta temprana basados en aprendizaje profundo.

---

## 13.1 Fundamentos de Deep Learning en Salud Publica

### Aplicaciones de Redes Neuronales en Epidemiologia

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

print("DEEP LEARNING APLICADO A EPIDEMIOLOGIA")
print("=" * 70)

# Configuracion de TensorFlow para mejor rendimiento
tf.config.threading.set_intra_op_parallelism_threads(2)
tf.config.threading.set_inter_op_parallelism_threads(2)

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
```

---

## 13.2 Sistema de Prediccion de Brotes con Redes Neuronales

### Clase para Modelado Predictivo con Deep Learning

```python
class SistemaDeepLearningEpidemiologico:
    """
    Sistema completo para aplicacion de Deep Learning en epidemiologia
    
    Caracteristicas:
    1. Redes neuronales para prediccion de casos
    2. LSTM para series temporales epidemiologicas
    3. CNN para analisis de imagenes medicas
    4. Autoencoders para deteccion de anomalias
    5. Transformers para procesamiento de informes clinicos
    """
    
    def __init__(self):
        self.modelos = {}
        self.historial_entrenamiento = {}
        self.resultados = {}
        self.datos = None
        
    def generar_datos_brotes_complejos(self, n_muestras=10000, n_caracteristicas=50):
        """
        Genera dataset complejo para entrenamiento de modelos de Deep Learning
        
        EXPLICACION:
        ------------
        Los brotes reales son el resultado de multiples factores interconectados:
        - Variables ambientales (temperatura, humedad, precipitacion)
        - Factores demograficos (densidad poblacional, edad promedio)
        - Comportamientos sociales (movilidad, uso de mascarillas)
        - Variables de salud (comorbilidades, acceso a servicios)
        - Factores temporales (estacionalidad, dia de la semana)
        
        Este metodo genera datos sinteticos que simulan estas complejas interacciones
        usando funciones no lineales y relaciones de alto orden.
        
        Parametros:
        -----------
        n_muestras : int
            Numero de muestras (registros) a generar
        n_caracteristicas : int
            Numero de caracteristicas (variables predictoras)
        
        Retorna:
        --------
        tuple : (X, y) - Caracteristicas y etiquetas
        """
        print(f"\nGENERANDO DATASET PARA DEEP LEARNING ({n_muestras} muestras, {n_caracteristicas} caracteristicas)")
        print("=" * 70)
        
        np.random.seed(42)
        
        # GENERACION: Caracteristicas (features) con diferentes distribuciones
        X = np.zeros((n_muestras, n_caracteristicas))
        
        # Grupo 1: Variables ambientales (normal distribuidas)
        print("Generando variables ambientales...")
        for i in range(5):
            X[:, i] = np.random.normal(25, 5, n_muestras).clip(10, 40)  # Temperatura
            X[:, i+5] = np.random.normal(60, 15, n_muestras).clip(30, 90)  # Humedad
            X[:, i+10] = np.random.exponential(2, n_muestras).clip(0, 10)  # Precipitacion
        
        # Grupo 2: Factores demograficos (distribuciones especificas)
        print("Generando factores demograficos...")
        X[:, 15] = np.random.normal(35, 15, n_muestras).clip(0, 100)  # Edad promedio
        X[:, 16] = np.random.lognormal(3, 0.5, n_muestras).clip(100, 10000)  # Densidad poblacional
        X[:, 17] = np.random.beta(2, 5, n_muestras)  # Proporcion ninos
        X[:, 18] = np.random.beta(5, 2, n_muestras)  # Proporcion adultos mayores
        
        # Grupo 3: Comportamientos sociales (correlacionados)
        print("Generando comportamientos sociales...")
        movilidad_base = np.random.normal(70, 15, n_muestras)
        X[:, 19] = movilidad_base.clip(0, 100)  # Movilidad
        X[:, 20] = (100 - movilidad_base * 0.7 + np.random.normal(0, 10, n_muestras)).clip(0, 100)  # Uso mascarillas
        X[:, 21] = np.random.binomial(1, 0.3, n_muestras)  # Eventos masivos
        X[:, 22] = np.random.uniform(0, 10, n_muestras)  # Distanciamiento social
        
        # Grupo 4: Variables de salud (distribuciones medicas)
        print("Generando variables de salud...")
        X[:, 23] = np.random.beta(3, 10, n_muestras)  # Prevalencia diabetes
        X[:, 24] = np.random.beta(4, 8, n_muestras)  # Prevalencia hipertension
        X[:, 25] = np.random.exponential(0.5, n_muestras).clip(0, 3)  # Comorbilidades promedio
        X[:, 26] = np.random.uniform(0, 100, n_muestras)  # Cobertura vacunacion
        
        # Grupo 5: Factores temporales y espaciales
        print("Generando factores temporales y espaciales...")
        X[:, 27] = np.random.randint(1, 13, n_muestras)  # Mes del ano
        X[:, 28] = np.random.randint(0, 7, n_muestras)  # Dia de la semana
        X[:, 29] = np.random.uniform(0, 1, n_muestras)  # Proximidad a centros urbanos
        
        # Grupo 6: Interacciones y caracteristicas derivadas (no lineales)
        print("Generando interacciones no lineales...")
        for i in range(30, n_caracteristicas):
            # Crear caracteristicas como combinaciones no lineales de las anteriores
            idx1, idx2 = np.random.choice(30, 2, replace=False)
            
            # Diferentes tipos de interacciones
            tipo_interaccion = np.random.choice(['producto', 'cociente', 'polinomio', 'trigonometrica'])
            
            if tipo_interaccion == 'producto':
                X[:, i] = X[:, idx1] * X[:, idx2]
            elif tipo_interaccion == 'cociente':
                # Evitar division por cero
                X[:, i] = X[:, idx1] / (X[:, idx2] + 1e-10)
            elif tipo_interaccion == 'polinomio':
                X[:, i] = X[:, idx1]**2 + X[:, idx2]**3
            else:  # trigonometrica
                X[:, i] = np.sin(X[:, idx1]) * np.cos(X[:, idx2])
        
        # NORMALIZACION: Estandarizar caracteristicas
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        
        # GENERACION: Variable objetivo (riesgo de brote)
        print("Generando variable objetivo (riesgo de brote)...")
        
        # Modelo complejo no lineal para el riesgo
        riesgo = np.zeros(n_muestras)
        
        # Componente 1: Factores ambientales (no lineal)
        temp_effect = 0.5 * (X[:, 0] - X[:, 0].mean())**2  # Efecto cuadratico temperatura
        humedad_effect = 0.3 * np.abs(X[:, 5] - 0.5)  # Humedad optima alrededor de 0.5
        riesgo += temp_effect + humedad_effect
        
        # Componente 2: Factores demograficos (interacciones)
        densidad_effect = 0.8 * X[:, 16] * (1 + X[:, 17])  # Densidad * proporcion ninos
        edad_effect = 0.4 * np.exp(-0.1 * X[:, 15])  # Efecto exponencial de edad
        riesgo += densidad_effect + edad_effect
        
        # Componente 3: Comportamientos sociales (umbrales)
        movilidad_effect = np.where(X[:, 19] > 1.0, 1.5 * X[:, 19], 0)  # Umbral movilidad
        mascarillas_effect = -0.7 * X[:, 20]  # Efecto protector
        eventos_effect = 2.0 * X[:, 21]  # Eventos masivos
        riesgo += movilidad_effect + mascarillas_effect + eventos_effect
        
        # Componente 4: Variables de salud (multiplicativas)
        comorbilidad_effect = X[:, 25] * (X[:, 23] + X[:, 24])  # Interaccion comorbilidades
        vacunacion_effect = -0.5 * X[:, 26]  # Efecto protector vacunacion
        riesgo += comorbilidad_effect + vacunacion_effect
        
        # Componente 5: Estacionalidad (funcion periodica)
        estacionalidad = 0.6 * np.sin(2 * np.pi * X[:, 27] / 12)  # Estacionalidad anual
        riesgo += estacionalidad
        
        # Componente 6: Ruido aleatorio no gaussiano
        ruido = np.random.standard_t(3, n_muestras) * 0.5  # Distribucion t-student (colas pesadas)
        riesgo += ruido
        
        # BINARIZACION: Convertir riesgo continuo a etiqueta binaria
        # Umbral adaptativo basado en percentil
        percentil_75 = np.percentile(riesgo, 75)
        y = (riesgo > percentil_75).astype(int)
        
        # Balance de clases
        n_brotes = y.sum()
        n_no_brotes = len(y) - n_brotes
        
        print(f"\nESTADISTICAS DEL DATASET GENERADO:")
        print("-" * 40)
        print(f"Muestras totales: {n_muestras}")
        print(f"Caracteristicas: {n_caracteristicas}")
        print(f"Casos de brote (clase 1): {n_brotes} ({n_brotes/n_muestras*100:.1f}%)")
        print(f"Casos sin brote (clase 0): {n_no_brotes} ({n_no_brotes/n_muestras*100:.1f}%)")
        print(f"Riesgo promedio: {riesgo.mean():.3f} +/- {riesgo.std():.3f}")
        
        # Almacenar datos
        self.datos = {
            'X': X,
            'y': y,
            'riesgo': riesgo,
            'scaler': scaler,
            'estadisticas': {
                'n_muestras': n_muestras,
                'n_caracteristicas': n_caracteristicas,
                'n_brotes': n_brotes,
                'n_no_brotes': n_no_brotes,
                'balance': n_brotes / n_muestras
            }
        }
        
        return X, y
    
    def crear_red_neuronal_multicapa(self, n_caracteristicas, n_clases=2):
        """
        Crea una red neuronal multicapa (MLP) para clasificacion
        
        EXPLICACION:
        ------------
        Las redes neuronales multicapa (MLP) son modelos fundamentales
        en Deep Learning que pueden aprender relaciones no lineales complejas.
        
        Estructura tipica:
        1. Capa de entrada: Recibe las caracteristicas
        2. Capas ocultas: Aprenden representaciones intermedias
        3. Capa de salida: Produce la prediccion final
        
        En epidemiologia, las MLP pueden:
        - Capturar interacciones complejas entre factores de riesgo
        - Aprender patrones no lineales en los datos
        - Generalizar a nuevas situaciones epidemiológicas
        
        Parametros:
        -----------
        n_caracteristicas : int
            Numero de caracteristicas de entrada
        n_clases : int
            Numero de clases de salida (default: 2 para binario)
        
        Retorna:
        --------
        keras.Model : Modelo de red neuronal compilado
        """
        print(f"\nCREANDO RED NEURONAL MULTICAPA")
        print(f"Caracteristicas de entrada: {n_caracteristicas}")
        print(f"Clases de salida: {n_clases}")
        print("-" * 50)
        
        # DISENO: Arquitectura de la red
        # EXPLICACION: Usamos una arquitectura profunda pero no excesivamente compleja
        # para evitar overfitting en datos epidemiologicos que suelen ser limitados
        
        modelo = keras.Sequential([
            # Capa de entrada
            layers.Input(shape=(n_caracteristicas,)),
            
            # EXPLICACION Capa 1: Primera capa oculta
            # - 64 neuronas: Balance entre capacidad y riesgo de overfitting
            # - ReLU: Funcion de activacion no lineal estandar
            # - Dropout 0.3: Regularizacion para prevenir overfitting
            layers.Dense(64, activation='relu', 
                        kernel_initializer='he_normal',
                        name='capa_oculta_1'),
            layers.BatchNormalization(name='batch_norm_1'),
            layers.Dropout(0.3, name='dropout_1'),
            
            # EXPLICACION Capa 2: Segunda capa oculta
            # - 32 neuronas: Reduccion progresiva de dimensionalidad
            # - ReLU: Mantiene no linealidad
            # - Dropout 0.2: Menor regularizacion en capas mas profundas
            layers.Dense(32, activation='relu',
                        kernel_initializer='he_normal',
                        name='capa_oculta_2'),
            layers.BatchNormalization(name='batch_norm_2'),
            layers.Dropout(0.2, name='dropout_2'),
            
            # EXPLICACION Capa 3: Tercera capa oculta
            # - 16 neuronas: Representacion compacta de features
            # - ReLU: No linealidad final antes de la salida
            layers.Dense(16, activation='relu',
                        kernel_initializer='he_normal',
                        name='capa_oculta_3'),
            layers.BatchNormalization(name='batch_norm_3'),
            
            # EXPLICACION Capa de salida
            # - n_clases neuronas: Una por cada clase
            # - Softmax para multiclase, Sigmoid para binaria
            layers.Dense(n_clases, activation='softmax' if n_clases > 1 else 'sigmoid',
                        name='capa_salida')
        ])
        
        # COMPILACION: Configurar el proceso de aprendizaje
        # EXPLICACION: La compilacion define:
        # - Optimizador: Como se actualizan los pesos (Adam es estandar)
        # - Funcion de perdida: Como se mide el error (binary_crossentropy para binario)
        # - Metricas: Como evaluar el rendimiento (accuracy, precision, recall)
        
        if n_clases > 1:
            # Clasificacion multiclase
            loss = 'categorical_crossentropy'
            metrics = ['accuracy', keras.metrics.Precision(name='precision'),
                      keras.metrics.Recall(name='recall')]
        else:
            # Clasificacion binaria
            loss = 'binary_crossentropy'
            metrics = ['accuracy', keras.metrics.Precision(name='precision'),
                      keras.metrics.Recall(name='recall'),
                      keras.metrics.AUC(name='auc')]
        
        modelo.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=loss,
            metrics=metrics
        )
        
        # RESUMEN: Mostrar arquitectura del modelo
        print("\nARQUITECTURA DE LA RED NEURONAL:")
        print("-" * 40)
        modelo.summary()
        
        # Almacenar modelo
        self.modelos['mlp'] = modelo
        
        return modelo
    
    def entrenar_red_neuronal(self, modelo, X_train, y_train,