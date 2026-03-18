# Modulo 14: Evaluacion de Modelos Predictivos en Epidemiologia

## Objetivo del Modulo
Dominar tecnicas avanzadas de evaluacion y validacion de modelos predictivos en epidemiologia, incluyendo metricas de rendimiento, validacion cruzada, analisis de curvas ROC, comparacion de modelos y interpretacion de resultados para la toma de decisiones en salud publica.

---

## 14.1 Fundamentos de Evaluacion de Modelos en Salud

### Importancia de la Evaluacion Rigurosa en Modelos Epidemiologicos

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                           roc_auc_score, roc_curve, precision_recall_curve,
                           confusion_matrix, classification_report,
                           mean_squared_error, mean_absolute_error, r2_score)
from sklearn.model_selection import (cross_val_score, cross_validate,
                                   StratifiedKFold, TimeSeriesSplit,
                                   learning_curve, validation_curve)
from sklearn.calibration import calibration_curve
import scipy.stats as stats
import warnings
warnings.filterwarnings('ignore')

print("EVALUACION DE MODELOS PREDICTIVOS EN EPIDEMIOLOGIA")
print("=" * 70)

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
```

---

## 14.2 Sistema de Evaluacion Integral de Modelos

### Clase para Evaluacion Completa de Modelos Predictivos

```python
class EvaluadorModelosEpidemiologicos:
    """
    Sistema completo para evaluacion de modelos predictivos en epidemiologia
    
    Caracteristicas:
    1. Metricas de clasificacion y regresion
    2. Validacion cruzada avanzada
    3. Analisis de curvas ROC y Precision-Recall
    4. Comparacion estadistica de modelos
    5. Interpretacion clinica y de salud publica
    6. Analisis de calibracion y confianza
    """
    
    def __init__(self):
        self.modelos = {}
        self.resultados = {}
        self.comparaciones = {}
        self.recomendaciones = {}
        
    def generar_datos_evaluacion(self, n_muestras=2000, balance=0.3):
        """
        Genera dataset para evaluacion de modelos con caracteristicas controladas
        
        EXPLICACION:
        ------------
        Para evaluar correctamente modelos predictivos, necesitamos datos con:
        1. Diferentes niveles de separabilidad entre clases
        2. Varios niveles de ruido
        3. Diferentes distribuciones de clases
        4. Caracteristicas con diferente poder predictivo
        
        Este metodo genera datos sinteticos donde podemos controlar estos parametros
        y asi entender como se comportan diferentes metricas de evaluacion.
        
        Parametros:
        -----------
        n_muestras : int
            Numero total de muestras
        balance : float
            Proporcion de casos positivos (0.3 = 30% positivos)
        
        Retorna:
        --------
        tuple : (X, y_true, y_proba) - Caracteristicas, etiquetas verdaderas, probabilidades
        """
        print(f"\nGENERANDO DATOS PARA EVALUACION ({n_muestras} muestras, {balance*100:.0f}% positivos)")
        print("=" * 60)
        
        np.random.seed(42)
        
        # GENERACION: Caracteristicas con diferente poder predictivo
        n_caracteristicas = 10
        X = np.zeros((n_muestras, n_caracteristicas))
        
        # Caracteristica 1: Muy predictiva (alta separabilidad)
        # EXPLICACION: Esta caracteristica separa bien las clases
        media_positivos = 2.0
        media_negativos = -2.0
        std = 1.0
        
        n_positivos = int(n_muestras * balance)
        n_negativos = n_muestras - n_positivos
        
        X[:n_positivos, 0] = np.random.normal(media_positivos, std, n_positivos)
        X[n_positivos:, 0] = np.random.normal(media_negativos, std, n_negativos)
        
        # Caracteristica 2: Moderadamente predictiva
        media_positivos = 1.0
        media_negativos = -1.0
        std = 1.5
        
        X[:n_positivos, 1] = np.random.normal(media_positivos, std, n_positivos)
        X[n_positivos:, 1] = np.random.normal(media_negativos, std, n_negativos)
        
        # Caracteristica 3: Poco predictiva
        media_positivos = 0.5
        media_negativos = -0.5
        std = 2.0
        
        X[:n_positivos, 2] = np.random.normal(media_positivos, std, n_positivos)
        X[n_positivos:, 2] = np.random.normal(media_negativos, std, n_negativos)
        
        # Caracteristicas 4-7: Predictivas solo en combinacion (interacciones)
        for i in range(3, 7):
            # Caracteristicas con patrones complejos
            X[:n_positivos, i] = np.random.normal(0, 1, n_positivos)
            X[n_positivos:, i] = np.random.normal(0, 1, n_negativos)
            
            # Crear interacciones no lineales
            if i == 3:
                # Interaccion cuadratica
                X[:, i] = X[:, 0]**2 * 0.3 + X[:, 1] * 0.2
            elif i == 4:
                # Interaccion producto
                X[:, i] = X[:, 0] * X[:, 1] * 0.4
            elif i == 5:
                # Interaccion trigonometrica
                X[:, i] = np.sin(X[:, 0]) * np.cos(X[:, 1]) * 0.5
        
        # Caracteristicas 8-10: Ruido puro (no predictivas)
        for i in range(7, 10):
            X[:, i] = np.random.normal(0, 1, n_muestras)
        
        # GENERACION: Etiquetas verdaderas
        y_true = np.zeros(n_muestras, dtype=int)
        y_true[:n_positivos] = 1
        
        # Mezclar los datos
        indices = np.random.permutation(n_muestras)
        X = X[indices]
        y_true = y_true[indices]
        
        # GENERACION: Probabilidades predichas por diferentes tipos de modelos
        # EXPLICACION: Simulamos predicciones de modelos con diferentes caracteristicas:
        # 1. Modelo bien calibrado
        # 2. Modelo sobreconfiado
        # 3. Modelo subconfiado
        # 4. Modelo con sesgo
        
        # Probabilidades base (logisticas de combinacion lineal)
        scores = (X[:, 0] * 0.5 + X[:, 1] * 0.3 + X[:, 2] * 0.2 +
                 X[:, 3] * 0.4 + X[:, 4] * 0.3 + X[:, 5] * 0.2)
        
        # Convertir scores a probabilidades usando sigmoide
        proba_base = 1 / (1 + np.exp(-scores))
        
        # Modelo 1: Bien calibrado (probabilidades realistas)
        y_proba_calibrado = proba_base.copy()
        
        # Modelo 2: Sobreconfiado (probabilidades extremas)
        # EXPLICACION: Tiende a predecir probabilidades cerca de 0 o 1
        y_proba_sobreconfiado = np.where(proba_base > 0.5,
                                        proba_base**0.5,  # Empuja hacia 1
                                        1 - (1 - proba_base)**0.5)  # Empuja hacia 0
        
        # Modelo 3: Subconfiado (probabilidades conservadoras)
        # EXPLICACION: Tiende a predecir probabilidades cerca de 0.5
        y_proba_subconfiado = 0.5 + (proba_base - 0.5) * 0.5
        
        # Modelo 4: Con sesgo (sobreestima una clase)
        # EXPLICACION: Sesgo sistematico hacia positivos o negativos
        y_proba_sesgado = np.where(y_true == 1,
                                  proba_base * 1.2,  # Sobrestima positivos
                                  proba_base * 0.8)   # Subestima negativos
        y_proba_sesgado = np.clip(y_proba_sesgado, 0, 1)
        
        # Modelo 5: Aleatorio (linea base)
        y_proba_aleatorio = np.random.uniform(0, 1, n_muestras)
        
        print(f"\nESTADISTICAS DEL DATASET DE EVALUACION:")
        print("-" * 40)
        print(f"Muestras totales: {n_muestras}")
        print(f"Positivos: {y_true.sum()} ({y_true.mean()*100:.1f}%)")
        print(f"Negativos: {n_muestras - y_true.sum()} ({(1-y_true.mean())*100:.1f}%)")
        
        print(f"\nPROBABILIDADES PREDICHAS (estadisticas):")
        print("-" * 40)
        modelos_proba = {
            'Calibrado': y_proba_calibrado,
            'Sobreconfiado': y_proba_sobreconfiado,
            'Subconfiado': y_proba_subconfiado,
            'Sesgado': y_proba_sesgado,
            'Aleatorio': y_proba_aleatorio
        }
        
        for nombre, proba in modelos_proba.items():
            print(f"{nombre:15} - Media: {proba.mean():.3f}, Std: {proba.std():.3f}, "
                  f"Min: {proba.min():.3f}, Max: {proba.max():.3f}")
        
        # Almacenar datos
        self.datos_evaluacion = {
            'X': X,
            'y_true': y_true,
            'modelos_proba': modelos_proba,
            'estadisticas': {
                'n_muestras': n_muestras,
                'n_positivos': y_true.sum(),
                'n_negativos': n_muestras - y_true.sum(),
                'balance': y_true.mean()
            }
        }
        
        return X, y_true, modelos_proba
    
    def calcular_metricas_clasificacion(self, y_true, y_pred, y_proba=None, umbral=0.5):
        """
        Calcula metricas completas de clasificacion
        
        EXPLICACION:
        ------------
        En epidemiologia, diferentes metricas son importantes segun el contexto:
        
        1. BROTES GRAVES (prioridad: evitar falsos negativos):
           - Recall/Sensibilidad es crucial
           - Preferimos sobre-diagnosticar que sub-diagnosticar
        
        2. RECURSOS LIMITADOS (prioridad: evitar falsos positivos):
           - Precision/Valor Predictivo Positivo es crucial
           - No podemos desperdiciar recursos en falsas alarmas
        
        3. VIGILANCIA RUTINARIA (prioridad: balance):
           - F1-Score o AUC-ROC
           - Balance entre sensibilidad y precision
        
        Esta funcion calcula todas las metricas relevantes y proporciona
        interpretacion especifica para contextos epidemiologicos.
        
        Parametros:
        -----------
        y_true : array
            Etiquetas verdaderas (0 o 1)
        y_pred : array
            Etiquetas predichas (0 o 1)
        y_proba : array, optional
            Probabilidades predichas (para AUC-ROC)
        umbral : float
            Umbral para convertir probabilidades a etiquetas
        
        Retorna:
        --------
        dict : Diccionario con todas las metricas calculadas
        """
        print(f"\nCALCULANDO METRICAS DE CLASIFICACION (umbral={umbral})")
        print("=" * 60)
        
        # VALIDACION: Verificar entradas
        if len(y_true) != len(y_pred):
            raise ValueError(f"Longitudes diferentes: y_true={len(y_true)}, y_pred={len(y_pred)}")
        
        if y_proba is not None and len(y_true) != len(y_proba):
            raise ValueError(f"Longitudes diferentes: y_true={len(y_true)}, y_proba={len(y_proba)}")
        
        # CALCULO: Metricas basicas
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # CALCULO: Metricas adicionales
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Tasa de falsos positivos (FPR)
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # Tasa de falsos negativos (FNR)
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # Valor predictivo negativo (NPV)
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        # CALCULO: Metricas basadas en probabilidades (si estan disponibles)
        metricas_proba = {}
        if y_proba is not None:
            # AUC-ROC (Area bajo la curva ROC)
            try:
                auc_roc = roc_auc_score(y_true, y_proba)
                metricas_proba['auc_roc'] = auc_roc
            except:
                metricas_proba['auc_roc'] = None
            
            # AUC-PR (Area bajo la curva Precision-Recall)
            # IMPORTANTE: Mas informativa que AUC-ROC cuando hay desbalance de clases
            try:
                precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_proba)
                # Calcular AUC-PR usando regla del trapecio
                auc_pr = 0
                for i in range(1, len(precision_vals)):
                    auc_pr += (recall_vals[i] - recall_vals[i-1]) * precision_vals[i]
                metricas_proba['auc_pr'] = auc_pr
            except:
                metricas_proba['auc_pr'] = None
            
            # Log Loss (Perdida logaritmica)
            # Penaliza fuertemente predicciones confianzas pero incorrectas
            eps = 1e-15
            y_proba_clipped = np.clip(y_proba, eps, 1-eps)
            log_loss = -np.mean(y_true * np.log(y_proba_clipped) + 
                               (1 - y_true) * np.log(1 - y_proba_clipped))
            metricas_proba['log_loss'] = log_loss
        
        # CALCULO: Metricas especificas para epidemiologia
        # Número necesario a evaluar (NNE) para encontrar un caso positivo
        nne = 1 / precision if precision > 0 else float('inf')
        
        # Odds Ratio de la prediccion
        or_prediccion = (tp * tn) / (fp * fn) if (fp * fn) > 0 else float('inf')
        
        # Kappa de Cohen (acuerdo mas alla del azar)
        n = len(y_true)
        p0 = accuracy
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
        kappa = (p0 - pe) / (1 - pe) if (1 - pe) > 0 else 0
        
        # ALMACENAMIENTO: Todas las metricas
        metricas = {
            'basicas': {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'kappa': kappa
            },
            'matriz_confusion': {
                'true_negatives': tn,
                'false_positives': fp,
                'false_negatives': fn,
                'true_positives': tp,
                'confusion_matrix': [[tn, fp], [fn, tp]]
            },
            'tasas': {
                'false_positive_rate': fpr,
                'false_negative_rate': fnr,
                'negative_predictive_value': npv
            },
            'epidemiologicas': {
                'number_needed_to_evaluate': nne,
                'odds_ratio': or_prediccion,
                'sensitivity': recall,  # Sinonimo de recall
                'specificity': 1 - fpr,  # 1 - FPR
                'positive_predictive_value': precision,  # Sinonimo de precision
                'negative_predictive_value': npv
            }
        }
        
        if metricas_proba:
            metricas['probabilisticas'] = metricas_proba
        
        # INTERPRETACION: Mostrar resultados con