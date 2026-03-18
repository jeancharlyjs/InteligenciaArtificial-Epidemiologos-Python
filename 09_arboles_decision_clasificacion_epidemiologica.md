# Modulo 9: Arboles de Decision en Clasificacion Epidemiologica

## Objetivo del Modulo
Implementar y aplicar arboles de decision para clasificacion de casos epidemiologicos, identificacion de factores de riesgo y desarrollo de sistemas de decision clinica automatizados.

---

## EXPLICACION DEL MODULO

### ¿Que son los arboles de decision y por que son utiles en epidemiologia?

**DEFINICION:**
Los arboles de decision son modelos de machine learning que toman decisiones
basadas en una serie de preguntas sobre las caracteristicas de los datos.

**ANALOGIA MEDICA:**
Un arbol de decision es como el proceso de diagnostico de un medico:
1. **Pregunta 1**: ¿El paciente tiene fiebre? (Si/No)
2. **Si tiene fiebre**: ¿Tiene erupcion cutanea? (Si/No)
3. **Si tiene erupcion**: ¿La erupcion es maculopapular? (Si/No)
4. **Resultado**: Diagnostico probable (ej: Dengue, Sarampion, etc.)

**VENTAJAS EN EPIDEMIOLOGIA:**
1. **Interpretabilidad**: Facil de entender y explicar a no expertos
2. **Manejo de variables mixtas**: Funciona con numericas y categoricas
3. **No requiere normalizacion**: Menos preprocesamiento que otros modelos
4. **Identifica interacciones**: Captura relaciones complejas entre variables

**APLICACIONES PRACTICAS:**
1. **Triage automatizado**: Clasificar severidad de casos en emergencias
2. **Diagnostico asistido**: Ayudar a diagnosticar enfermedades similares
3. **Identificacion de brotes**: Detectar patrones que indican brotes
4. **Asignacion de recursos**: Decidir donde enviar equipos medicos

### Ejemplo real: Arbol para COVID-19
```
¿Edad > 60? → Si → ¿Tiene comorbilidades? → Si → ALTO RIESGO
                              ↓
                              No → RIESGO MODERADO
                ↓
                No → ¿Tiene sintomas respiratorios? → Si → RIESGO MODERADO
                                      ↓
                                      No → BAJO RIESGO
```

---

## 9.1 Fundamentos de Arboles de Decision en Salud

### Importancia de los Arboles de Decision en Epidemiologia

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("ARBOLES DE DECISION EN CLASIFICACION EPIDEMIOLOGICA")
print("=" * 70)

# EXPLICACION: Importamos librerias para arboles de decision
# - sklearn.tree: Implementacion de arboles de decision
# - plot_tree: Para visualizar el arbol graficamente
# - export_text: Para mostrar el arbol como texto (facil lectura)
# - GridSearchCV: Para optimizar hiperparametros automaticamente

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("Librerias cargadas para arboles de decision")
print("Listo para crear sistemas de decision clinica automatizados")
```

---

## 9.2 Sistema de Clasificacion Epidemiologica con Arboles de Decision

### Dataset para Clasificacion de Severidad de Casos

```python
class SistemaClasificacionEpidemiologica:
    """
    Sistema completo para clasificacion epidemiologica usando arboles de decision
    
    Aplicaciones:
    1. Clasificacion de severidad de casos
    2. Identificacion de factores de riesgo
    3. Sistemas de triage automatizado
    4. Prediccion de desenlaces clinicos
    """
    
    def __init__(self):
        self.modelos = {}
        self.resultados = {}
        self.datos = None
        self.importancia_variables = {}
        
    def generar_datos_clasificacion(self, n_pacientes=2000):
        """
        Genera dataset simulado para clasificacion epidemiologica
        
        Parametros:
        -----------
        n_pacientes : int
            Numero de pacientes a simular
        """
        print(f"\nGENERANDO DATASET PARA CLASIFICACION EPIDEMIOLOGICA ({n_pacientes} pacientes)")
        print("-" * 70)
        
        np.random.seed(42)
        
        # Variables demograficas y clinicas
        datos = {
            'id_paciente': [f'P{str(i).zfill(6)}' for i in range(n_pacientes)],
            'edad': np.random.normal(45, 20, n_pacientes).clip(0, 100),
            'sexo': np.random.choice(['M', 'F'], n_pacientes, p=[0.48, 0.52]),
            'comorbilidades': np.random.poisson(0.8, n_pacientes).clip(0, 5),
            'imc': np.random.normal(26, 5, n_pacientes).clip(15, 45),
            'fumador': np.random.binomial(1, 0.25, n_pacientes),
            'diabetico': np.random.binomial(1, 0.15, n_pacientes),
            'hipertenso': np.random.binomial(1, 0.30, n_pacientes),
            'vacunado': np.random.binomial(1, 0.70, n_pacientes)
        }
        
        # Variables clinicas al ingreso
        datos['temperatura'] = np.random.normal(37.5, 1.2, n_pacientes).clip(35, 42)
        datos['frecuencia_respiratoria'] = np.random.normal(20, 6, n_pacientes).clip(10, 40)
        datos['saturacion_oxigeno'] = np.random.normal(95, 4, n_pacientes).clip(70, 100)
        datos['presion_sistolica'] = np.random.normal(130, 20, n_pacientes).clip(80, 200)
        datos['leucocitos'] = np.random.lognormal(2.5, 0.3, n_pacientes).clip(2, 30)
        datos['linfocitos'] = np.random.lognormal(1.8, 0.4, n_pacientes).clip(0.5, 10)
        
        # Sintomas
        sintomas = ['fiebre', 'tos', 'disnea', 'cefalea', 'mialgia', 'odinofagia', 'diarrea']
        for sintoma in sintomas:
            # Probabilidad base mas efecto de edad
            prob_base = np.random.uniform(0.1, 0.6)
            prob_edad = datos['edad'] / 100 * 0.3
            prob_total = np.clip(prob_base + prob_edad, 0, 1)
            datos[sintoma] = np.random.binomial(1, prob_total, n_pacientes)
        
        # Variable objetivo: severidad (3 categorias)
        # Calcular score de riesgo
        score_riesgo = np.zeros(n_pacientes)
        
        # Factores de riesgo conocidos
        score_riesgo += (datos['edad'] > 65) * 2
        score_riesgo += (datos['edad'] > 80) * 1
        score_riesgo += datos['comorbilidades'] * 0.5
        score_riesgo += datos['diabetico'] * 1.5
        score_riesgo += datos['hipertenso'] * 1.0
        score_riesgo += (datos['imc'] > 30) * 1.0
        score_riesgo += datos['fumador'] * 0.8
        
        # Factores clinicos
        score_riesgo += (datos['temperatura'] > 38.5) * 1.0
        score_riesgo += (datos['frecuencia_respiratoria'] > 24) * 1.5
        score_riesgo += (datos['saturacion_oxigeno'] < 92) * 2.0
        score_riesgo += (datos['leucocitos'] > 12) * 0.5
        score_riesgo += (datos['linfocitos'] < 1.0) * 1.0
        
        # Sintomas graves
        score_riesgo += datos['disnea'] * 1.5
        
        # Efecto protector
        score_riesgo -= datos['vacunado'] * 1.0
        
        # Ruido aleatorio
        score_riesgo += np.random.normal(0, 1, n_pacientes)
        
        # Clasificar en 3 categorias de severidad
        # Basado en percentiles del score
        p33 = np.percentile(score_riesgo, 33)
        p66 = np.percentile(score_riesgo, 66)
        
        severidad = np.zeros(n_pacientes, dtype=int)
        severidad[score_riesgo <= p33] = 0  # Leve
        severidad[(score_riesgo > p33) & (score_riesgo <= p66)] = 1  # Moderado
        severidad[score_riesgo > p66] = 2  # Grave
        
        datos['severidad'] = severidad
        datos['score_riesgo'] = score_riesgo
        
        # Mapear a etiquetas descriptivas
        mapeo_severidad = {0: 'Leve', 1: 'Moderado', 2: 'Grave'}
        datos['severidad_categoria'] = [mapeo_severidad[s] for s in severidad]
        
        # Crear DataFrame
        df = pd.DataFrame(datos)
        
        # Variables adicionales derivadas
        df['edad_categoria'] = pd.cut(df['edad'], 
                                     bins=[0, 18, 40, 65, 100],
                                     labels=['Nino', 'Joven', 'Adulto', 'Adulto Mayor'])
        
        df['saturacion_categoria'] = pd.cut(df['saturacion_oxigeno'],
                                          bins=[0, 90, 94, 100],
                                          labels=['Critica', 'Moderada', 'Normal'])
        
        print(f"Dataset creado: {len(df)} pacientes, {len(df.columns)} variables")
        print(f"\nDISTRIBUCION DE SEVERIDAD:")
        distribucion = df['severidad_categoria'].value_counts()
        for categoria, count in distribucion.items():
            porcentaje = count / len(df) * 100
            print(f"  * {categoria}: {count} pacientes ({porcentaje:.1f}%)")
        
        self.datos = df
        return df
    
    def preparar_datos_clasificacion(self, test_size=0.2):
        """
        Prepara datos para entrenamiento de modelo de clasificacion
        
        Parametros:
        -----------
        test_size : float
            Proporcion de datos para prueba
        """
        if self.datos is None:
            print("Primero debe generar los datos")
            return None
        
        df = self.datos.copy()
        
        # Variables predictoras (features)
        features_numericas = [
            'edad', 'comorbilidades', 'imc',
            'temperatura', 'frecuencia_respiratoria', 'saturacion_oxigeno',
            'presion_sistolica', 'leucocitos', 'linfocitos'
        ]
        
        features_categoricas = [
            'sexo', 'fumador', 'diabetico', 'hipertenso', 'vacunado',
            'fiebre', 'tos', 'disnea', 'cefalea', 'mialgia', 'odinofagia', 'diarrea'
        ]
        
        features = features_numericas + features_categoricas
        
        # Variable objetivo
        target = 'severidad'
        
        # Separar features y target
        X = df[features]
        y = df[target]
        
        # Codificar variables categoricas
        X_encoded = pd.get_dummies(X, columns=['sexo'], drop_first=True)
        
        # Dividir en entrenamiento y prueba
        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Estandarizar variables numericas
        scaler = StandardScaler()
        
        # Identificar columnas numericas
        numeric_cols = features_numericas + [col for col in X_encoded.columns 
                                           if col not in features_numericas and col != 'sexo_M']
        
        X_train_scaled = X_train.copy()
        X_test_scaled = X_test.copy()
        
        X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
        X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])
        
        self.datos_preparados = {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'features': X_encoded.columns.tolist(),
            'scaler': scaler,
            'feature_names': features
        }
        
        print(f"\nDATOS PREPARADOS PARA CLASIFICACION")
        print(f"Variables predictoras: {len(features)}")
        print(f"Entrenamiento: {len(X_train)} muestras")
        print(f"Prueba: {len(X_test)} muestras")
        print(f"Clases: {len(np.unique(y))} (Leve, Moderado, Grave)")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def entrenar_arbol_decision_clasificacion(self, max_depth=None, min_samples_split=2):
        """
        Entrena arbol de decision para clasificacion multiclase
        
        Parametros:
        -----------
        max_depth : int, optional
            Profundidad maxima del arbol
        min_samples_split : int
            Minimo de muestras para dividir un nodo
        """
        if self.datos_preparados is None:
            print("Primero debe preparar los datos")
            return None
        
        X_train = self.datos_preparados['X_train']
        y_train = self.datos_preparados['y_train']
        feature_names = self.datos_preparados['features']
        
        print(f"\nENTRENANDO ARBOL DE DECISION PARA CLASIFICACION")
        print("-" * 60)
        
        # Crear y entrenar modelo
        arbol = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42,
            class_weight='balanced'  # Balancear clases desbalanceadas
        )
        
        arbol.fit(X_train, y_train)
        
        # Evaluar en entrenamiento
        y_pred_train = arbol.predict(X_train)
        accuracy_train = accuracy_score(y_train, y_pred_train)
        
        # Validacion cruzada
        cv_scores = cross_val_score(arbol, X_train, y_train, cv=5, scoring='accuracy')
        
        print("RESULTADOS EN ENTRENAMIENTO:")
        print(f"  * Accuracy: {accuracy_train:.4f}")
        print(f"  * Accuracy CV (5-fold): {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        # Informacion del arbol
        print(f"\nINFORMACION DEL ARBOL:")
        print(f"  * Profundidad: {arbol.get_depth()}")
        print(f"  * Nodos hoja: {arbol.get_n_leaves()}")
        print(f"  * Caracteristicas usadas: {np.sum(arbol.feature_importances_ > 0)}/{len(feature_names)}")
        
        # Almacenar modelo
        self.modelos['arbol_clasificacion'] = {
            'model': arbol,
            'feature_names': feature_names,
            'metricas_entrenamiento': {
                'accuracy': accuracy_train,
                'cv_scores': cv_scores
            }
        }
        
        # Calcular importancia de variables
        self._calcular_importancia_variables(arbol, feature_names)
        
        return arbol
    
    def _calcular_importancia_variables(self, arbol, feature_names):
        """Calcula y almacena la importancia de variables"""
        importancia = arbol.feature_importances_
        
        # Crear DataFrame con importancia
        df_importancia = pd.DataFrame({
            'variable': feature_names,
            'importancia': importancia
        })
        
        # Ordenar por importancia
        df_importancia = df_importancia.sort_values('importancia', ascending=False)
        
        # Filtrar variables con importancia > 0
        df_importancia = df_importancia[df_importancia['importancia'] > 0]
        
        self.importancia_variables['arbol_clasificacion'] = df_importancia
        
        print(f"\nTOP 10 VARIABLES MAS IMPORTANTES:")
        print("-" * 40)
        for i, row in df_importancia.head(10).iterrows():
            print(f"  {row['variable']:30} : {row['importancia']:.4f}")
    
    def evaluar_arbol_clasificacion(self):
        """
        Evalua el arbol de decision en datos de prueba
        """
        if 'arbol_clasificacion' not in self.modelos:
            print("Primero debe entrenar el modelo")
            return None
        
        arbol = self.modelos['arbol_clasificacion']['model']
        X_test = self.datos_preparados['X_test']
        y_test = self.datos_preparados['y_test']
        
        # Predicciones
        y_pred = arbol.predict(X_test)
        y_pred_proba = arbol.predict_proba(X_test)
        
        # Metricas de evaluacion
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        
        # Matriz de confusion
        cm = confusion_matrix(y_test, y_pred)
        
        # Reporte de clasificacion
        class_report = classification_report(y_test, y_pred, 
                                           target_names=['Leve', 'Moderado', 'Grave'])
        
        print("\nEVALUACION EN DATOS DE PRUEBA:")
        print("-" * 60)
        print(f"  * Accuracy: {accuracy:.4f}")
        print(f"  * Precision: {precision:.4f}")
        print(f"  * Recall: {recall:.4f}")
        print(f"  * F1-Score: {f1:.4f}")
        
        print(f"\nMATRIZ DE CONFUSION:")
        print("-" * 40)
        print("           Prediccion")
        print("           Leve  Mod  Grave")
        print("Real Leve   {:4d}  {:3d}   {:4d}".format(cm[0,0], cm[0,1], cm[0,2]))
        print("     Mod    {:4d}  {:3d}   {:4d}".format(cm[1,0], cm[1,1], cm[1,2]))
        print("     Grave  {:4d}  {:3d}   {:4d}".format(cm[2,