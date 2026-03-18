# Modulo 8: Regresion Lineal y Logistica Aplicada a Contagios

## Objetivo del Modulo
Aplicar tecnicas de regresion lineal y logistica para modelar y predecir variables epidemiologicas, incluyendo la prediccion de casos, identificacion de factores de riesgo y estimacion de probabilidades de contagio.

---

## EXPLICACION DEL MODULO

### ¿Por que usamos regresion en epidemiologia?

**REGRESION LINEAL: Para predecir valores continuos**
- **Ejemplo**: Predecir numero de casos futuros basado en tendencias
- **Aplicacion**: Modelar relacion entre temperatura y casos de dengue
- **Resultado**: "Por cada 1°C de aumento, hay 50 casos mas de dengue"

**REGRESION LOGISTICA: Para predecir probabilidades binarias**
- **Ejemplo**: Predecir probabilidad de que una persona se contagie
- **Aplicacion**: Identificar factores de riesgo para hospitalizacion
- **Resultado**: "Diabeticos tienen 3 veces mas probabilidad de hospitalizacion"

### Diferencias clave:

| Caracteristica | Regresion Lineal | Regresion Logistica |
|----------------|------------------|---------------------|
| **Variable objetivo** | Continua (ej: numero de casos) | Binaria (ej: contagio si/no) |
| **Resultado** | Valor numerico | Probabilidad (0 a 1) |
| **Interpretacion** | "Aumenta en X unidades" | "Aumenta la probabilidad en X veces" |
| **Ejemplo epidemiologico** | Predecir casos diarios | Predecir riesgo individual |

### Aplicaciones practicas en salud publica:
1. **Identificacion de factores de riesgo**: ¿Que variables predicen brotes?
2. **Prediccion de carga hospitalaria**: ¿Cuantas camas necesitaremos?
3. **Evaluacion de intervenciones**: ¿Funciono la campana de vacunacion?
4. **Asignacion de recursos**: ¿Donde enviar equipos medicos?

---

## 8.1 Fundamentos de Regresion en Epidemiologia

### Importancia de los Modelos de Regresion en Salud Publica

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

print("REGRESION LINEAL Y LOGISTICA APLICADA A CONTAGIOS")
print("=" * 70)

# EXPLICACION: Importamos librerias para modelos de regresion
# - sklearn: Para implementacion practica de modelos
# - statsmodels: Para analisis estadistico detallado
# - scikit-learn metrics: Para evaluar calidad de predicciones
# - StandardScaler: Para normalizar variables (mejora modelos)

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("Librerias cargadas para modelos de regresion")
print("Listo para predecir casos y riesgos epidemiologicos")
```

---

## 8.2 Regresion Lineal para Prediccion de Casos

### Sistema de Prediccion Epidemiologica con Regresion Lineal

```python
class SistemaPrediccionEpidemiologica:
    """
    Sistema completo para prediccion de casos usando regresion lineal
    
    Implementa modelos para predecir:
    1. Casos futuros basados en tendencias historicas
    2. Impacto de intervenciones
    3. Factores que influyen en la transmision
    """
    
    def __init__(self):
        self.modelos = {}
        self.resultados = {}
        self.datos_entrenamiento = None
        self.datos_prueba = None
        
    def cargar_datos_epidemiologicos(self, n_dias=365):
        """
        Carga dataset epidemiologico simulado para analisis de regresion
        
        Parametros:
        -----------
        n_dias : int
            Numero de dias de datos a generar
        """
        print(f"\nGENERANDO DATASET EPIDEMIOLOGICO PARA REGRESION ({n_dias} dias)")
        print("-" * 60)
        
        np.random.seed(42)
        
        # Generar fechas
        fechas = pd.date_range(start='2024-01-01', periods=n_dias, freq='D')
        
        # Variables predictoras (features)
        datos = {
            'fecha': fechas,
            'dia_del_ano': np.arange(1, n_dias + 1),
            'dia_semana': fechas.dayofweek,  # 0=Lunes, 6=Domingo
            'mes': fechas.month,
            'temperatura_promedio': 25 + 10 * np.sin(2 * np.pi * np.arange(n_dias) / 365) + np.random.normal(0, 3, n_dias),
            'humedad_relativa': 60 + 20 * np.cos(2 * np.pi * np.arange(n_dias) / 180) + np.random.normal(0, 5, n_dias),
            'precipitacion': np.random.exponential(2, n_dias),
            'movilidad_promedio': 100 - 30 * np.sin(2 * np.pi * np.arange(n_dias) / 90) + np.random.normal(0, 10, n_dias),
            'eventos_masivos': np.random.binomial(1, 0.05, n_dias),  # 0/1
            'vacunacion_diaria': np.clip(np.random.normal(500, 200, n_dias), 0, None)
        }
        
        # Variable objetivo: casos diarios (con patrones complejos)
        # Base con estacionalidad y tendencia
        base_casos = 50 + 30 * np.sin(2 * np.pi * np.arange(n_dias) / 365)  # Estacionalidad anual
        base_casos += 20 * np.sin(2 * np.pi * np.arange(n_dias) / 7)       # Estacionalidad semanal
        base_casos += 0.1 * np.arange(n_dias)                              # Tendencia leve
        
        # Efecto de variables predictoras
        efecto_temperatura = 0.5 * (datos['temperatura_promedio'] - 25)
        efecto_humedad = 0.3 * (datos['humedad_relativa'] - 60)
        efecto_movilidad = 0.8 * (datos['movilidad_promedio'] - 100) / 10
        efecto_eventos = 15 * datos['eventos_masivos']
        efecto_vacunacion = -0.01 * datos['vacunacion_diaria']
        
        # Casos diarios con ruido
        casos_diarios = base_casos + efecto_temperatura + efecto_humedad + efecto_movilidad + efecto_eventos + efecto_vacunacion
        casos_diarios = np.clip(casos_diarios + np.random.normal(0, 10, n_dias), 0, None)
        
        datos['casos_diarios'] = casos_diarios.astype(int)
        
        # Crear DataFrame
        df = pd.DataFrame(datos)
        
        # Crear variables adicionales
        df['casos_ventana_7d'] = df['casos_diarios'].rolling(window=7, center=False).mean().fillna(method='bfill')
        df['casos_ventana_14d'] = df['casos_diarios'].rolling(window=14, center=False).mean().fillna(method='bfill')
        df['tendencia_7d'] = df['casos_diarios'].rolling(window=7, center=False).apply(lambda x: np.polyfit(range(len(x)), x, 1)[0]).fillna(0)
        
        # Variable binaria: brote (casos > percentil 75)
        umbral_brote = df['casos_diarios'].quantile(0.75)
        df['brote'] = (df['casos_diarios'] > umbral_brote).astype(int)
        
        print(f"Dataset creado: {len(df)} registros, {len(df.columns)} columnas")
        print(f"Rango de fechas: {df['fecha'].min().date()} a {df['fecha'].max().date()}")
        print(f"Casos totales: {df['casos_diarios'].sum():,}")
        print(f"Dias con brote: {df['brote'].sum()} ({df['brote'].mean()*100:.1f}%)")
        
        self.df_completo = df
        return df
    
    def preparar_datos_regresion_lineal(self, ventana_prediccion=7):
        """
        Prepara datos para regresion lineal multivariada
        
        Parametros:
        -----------
        ventana_prediccion : int
            Dias futuros a predecir
        """
        df = self.df_completo.copy()
        
        # Crear variable objetivo: casos en t+ventana_prediccion
        df['casos_futuros'] = df['casos_diarios'].shift(-ventana_prediccion)
        
        # Eliminar filas con NaN
        df = df.dropna()
        
        # Definir variables predictoras
        features = [
            'dia_del_ano', 'dia_semana', 'mes',
            'temperatura_promedio', 'humedad_relativa', 'precipitacion',
            'movilidad_promedio', 'eventos_masivos', 'vacunacion_diaria',
            'casos_ventana_7d', 'casos_ventana_14d', 'tendencia_7d'
        ]
        
        X = df[features]
        y = df['casos_futuros']
        
        # Dividir en entrenamiento y prueba (80/20)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=False
        )
        
        # Estandarizar features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.datos_entrenamiento = {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'features': features,
            'scaler': scaler,
            'ventana_prediccion': ventana_prediccion
        }
        
        print(f"\nDATOS PREPARADOS PARA REGRESION LINEAL")
        print(f"Variables predictoras: {len(features)}")
        print(f"Ventana de prediccion: {ventana_prediccion} dias")
        print(f"Entrenamiento: {len(X_train)} muestras")
        print(f"Prueba: {len(X_test)} muestras")
        
        return X_train_scaled, X_test_scaled, y_train, y_test
    
    def entrenar_regresion_lineal_multivariada(self):
        """
        Entrena modelo de regresion lineal multivariada
        """
        if self.datos_entrenamiento is None:
            print("Primero debe preparar los datos")
            return None
        
        X_train = self.datos_entrenamiento['X_train']
        y_train = self.datos_entrenamiento['y_train']
        features = self.datos_entrenamiento['features']
        
        print(f"\nENTRENANDO REGRESION LINEAL MULTIVARIADA")
        print("-" * 50)
        
        # Modelo 1: Scikit-learn (para prediccion)
        model_sklearn = LinearRegression()
        model_sklearn.fit(X_train, y_train)
        
        # Modelo 2: Statsmodels (para inferencia estadistica)
        X_train_sm = sm.add_constant(X_train)  # Agregar intercepto
        model_statsmodels = sm.OLS(y_train, X_train_sm).fit()
        
        # Evaluar en entrenamiento
        y_pred_train = model_sklearn.predict(X_train)
        mse_train = mean_squared_error(y_train, y_pred_train)
        r2_train = r2_score(y_train, y_pred_train)
        
        print("RESULTADOS EN ENTRENAMIENTO:")
        print(f"  * MSE: {mse_train:.2f}")
        print(f"  * RMSE: {np.sqrt(mse_train):.2f}")
        print(f"  * R^2: {r2_train:.4f}")
        
        # Validacion cruzada
        cv_scores = cross_val_score(model_sklearn, X_train, y_train, 
                                   cv=5, scoring='r2')
        print(f"  * R^2 CV (5-fold): {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        # Almacenar modelo
        self.modelos['regresion_lineal'] = {
            'model_sklearn': model_sklearn,
            'model_statsmodels': model_statsmodels,
            'features': features,
            'metricas_entrenamiento': {
                'mse': mse_train,
                'rmse': np.sqrt(mse_train),
                'r2': r2_train,
                'cv_scores': cv_scores
            }
        }
        
        return model_sklearn, model_statsmodels
    
    def evaluar_regresion_lineal(self):
        """
        Evalua el modelo de regresion lineal en datos de prueba
        """
        if 'regresion_lineal' not in self.modelos:
            print("Primero debe entrenar el modelo")
            return None
        
        model = self.modelos['regresion_lineal']['model_sklearn']
        X_test = self.datos_entrenamiento['X_test']
        y_test = self.datos_entrenamiento['y_test']
        
        # Predicciones
        y_pred = model.predict(X_test)
        
        # Metricas de evaluacion
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        mae = np.mean(np.abs(y_test - y_pred))
        
        # Error porcentual absoluto medio
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        print("\nEVALUACION EN DATOS DE PRUEBA:")
        print("-" * 50)
        print(f"  * MSE: {mse:.2f}")
        print(f"  * RMSE: {rmse:.2f}")
        print(f"  * MAE: {mae:.2f}")
        print(f"  * MAPE: {mape:.2f}%")
        print(f"  * R^2: {r2:.4f}")
        
        # Interpretacion del R^2
        print(f"\nINTERPRETACION:")
        print(f"  * El modelo explica el {r2*100:.1f}% de la variabilidad en los casos futuros")
        
        if r2 > 0.7:
            print("  * Excelente poder predictivo")
        elif r2 > 0.5:
            print("  * Buen poder predictivo")
        elif r2 > 0.3:
            print("  * Poder predictivo moderado")
        else:
            print("  * Poder predictivo limitado")
        
        # Almacenar resultados
        self.resultados['regresion_lineal'] = {
            'y_test': y_test,
            'y_pred': y_pred,
            'metricas': {
                'mse': mse,
                'rmse': rmse,
                'r2': r2,
                'mae': mae,
                'mape': mape
            }
        }
        
        return y_test, y_pred
    
    def analizar_coeficientes_regresion(self):
        """
        Analiza los coeficientes del modelo de regresion lineal
        """
        if 'regresion_lineal' not in self.modelos:
            print("Primero debe entrenar el modelo")
            return None
        
        model_statsmodels = self.modelos['regresion_lineal']['model_statsmodels']
        features = self.modelos['regresion_lineal']['features']
        
        print("\nANALISIS DE COEFICIENTES - REGRESION LINEAL")
        print("=" * 60)
        
        # Obtener resumen estadistico
        print(model_statsmodels.summary())
        
        # Extraer coeficientes y estadisticos
        coeficientes = model_statsmodels.params[1:]  # Excluir intercepto
        errores_estandar = model_statsmodels.bse[1:]
        valores_t = model_statsmodels.tvalues[1:]
        valores_p = model_statsmodels.pvalues[1:]
        
        # Crear DataFrame con resultados
        df_coeficientes = pd.DataFrame({
            'Variable': features,
            'Coeficiente': coeficientes,
            'Error_Estandar': errores_estandar,
            't_valor': valores_t,
            'p_valor': valores_p,
            'Significativo': valores_p < 0.05
        })
        
        print("\nCOEFICIENTES ESTANDARIZADOS (importancia relativa):")
        print("-" * 60)
        
        # Ordenar por valor absoluto del coeficiente
        df_coeficientes['Coeficiente_Abs'] = np.abs(df_coeficientes['Coeficiente'])
        df_coeficientes = df_coeficientes.sort_values('Coeficiente_Abs', ascending=False)
        
        for _, row in df_coeficientes.iterrows():
            signo = '+' if row['Coeficiente'] > 0 else '-'
            stars = '***' if row['p_valor'] < 0.001 else '**' if row['p_valor'] < 0.01 else '*' if row['p_valor'] < 0.05 else ''
            print(f"  {row['Variable']:25} {signo} {abs(row['Coeficiente']):.4f} {stars}")
        
        # Interpretacion epidemiologica
        print("\nINTERPRETACION EPIDEMIOLOGICA:")
        print("-" * 60)
        
        for _, row in df_coeficientes.head(5).iterrows():
            if row['Significativo']:
                if row['Coeficiente'] > 0:
                    efecto = "aumenta"
                else:
                    efecto = "disminuye"
                
                # Interpretacion especifica por variable
                interpretaciones = {
                    'temperatura_promedio': f"Un aumento de 1°C en la temperatura {efecto} los casos en {abs(row['Coeficiente']):.1f}",
                    'humedad_relativa': f"Un aumento del 1% en humedad {efecto} los casos en {abs(row['Coeficiente']):.1f}",
                    'movilidad_promedio': f"Un aumento del 1% en movilidad {efecto} los casos en {abs(row['Coeficiente']):.1f}",
                    'vacunacion_diaria': f"Cada 100 vacunas administradas {efecto} los casos en {abs(row['Coeficiente']*100):.1f}",
                    'casos_ventana_7d': f"Un aumento de 1 caso en el promedio de 7 dias {efecto} los casos futuros en {abs(row['Coeficiente']):.2f}",
                    't