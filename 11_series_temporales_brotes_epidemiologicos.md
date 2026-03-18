# Modulo 11: Series Temporales aplicadas a Brotes Epidemiologicos

## Objetivo del Modulo
Dominar tecnicas de analisis de series temporales para detectar, modelar y predecir patrones en datos epidemiologicos, incluyendo la identificacion de tendencias, estacionalidad y puntos de cambio en brotes de enfermedades.

---

## 11.1 Fundamentos de Series Temporales en Epidemiologia

### Importancia del Analisis Temporal en Salud Publica

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("SERIES TEMPORALES APLICADAS A BROTES EPIDEMIOLOGICOS")
print("=" * 70)

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
```

---

## 11.2 Sistema de Analisis de Series Temporales Epidemiologicas

### Clase para Analisis Completo de Series Temporales

```python
class AnalizadorSeriesTemporalesEpidemiologicas:
    """
    Sistema completo para analisis de series temporales en epidemiologia
    
    Caracteristicas:
    1. Descomposicion de series (tendencia, estacionalidad, residual)
    2. Pruebas de estacionariedad
    3. Modelado ARIMA/SARIMA
    4. Deteccion de anomalias y puntos de cambio
    5. Prediccion de casos futuros
    """
    
    def __init__(self):
        self.series = {}
        self.modelos = {}
        self.resultados = {}
        self.pronosticos = {}
        
    def cargar_datos_epidemiologicos_temporales(self, n_dias=730):
        """
        Carga dataset de series temporales epidemiologicas simuladas
        
        EXPLICACION:
        ------------
        Genera datos simulados de casos diarios con:
        - Tendencia a largo plazo
        - Estacionalidad semanal y anual
        - Brotes aleatorios
        - Ruido estocastico
        
        Estos patrones son tipicos en enfermedades infecciosas como:
        - Influenza (estacionalidad anual)
        - Dengue (estacionalidad relacionada con lluvias)
        - COVID-19 (multiple estacionalidad)
        
        Parametros:
        -----------
        n_dias : int
            Numero de dias de datos a generar (default: 2 anos)
        """
        print(f"\nGENERANDO SERIE TEMPORAL EPIDEMIOLOGICA ({n_dias} dias)")
        print("=" * 60)
        
        np.random.seed(42)
        
        # Generar fechas
        fechas = pd.date_range(start='2023-01-01', periods=n_dias, freq='D')
        
        # Componente base: Tendencia suave
        t = np.arange(n_dias)
        tendencia = 50 + 0.05 * t  # Tendencia creciente leve
        
        # Componente 1: Estacionalidad semanal (7 dias)
        # EXPLICACION: Muchas enfermedades muestran patrones semanales
        # debido a factores como reportes (menos fines de semana)
        estacionalidad_semanal = 20 * np.sin(2 * np.pi * t / 7)
        
        # Componente 2: Estacionalidad anual (365 dias)
        # EXPLICACION: Enfermedades estacionales como influenza
        estacionalidad_anual = 30 * np.sin(2 * np.pi * t / 365)
        
        # Componente 3: Brotes aleatorios
        # EXPLICACION: Simula brotes esporadicos
        brotes = np.zeros(n_dias)
        n_brotes = n_dias // 180  # Aprox 1 brote cada 6 meses
        
        for _ in range(n_brotes):
            inicio = np.random.randint(0, n_dias - 30)
            duracion = np.random.randint(14, 60)
            intensidad = np.random.uniform(50, 150)
            
            # Forma del brote (curva epidemiologica tipica)
            for i in range(duracion):
                if inicio + i < n_dias:
                    # Curva gaussiana para el brote
                    brotes[inicio + i] += intensidad * np.exp(-((i - duracion/2)**2) / (2*(duracion/6)**2))
        
        # Componente 4: Ruido aleatorio
        ruido = np.random.normal(0, 10, n_dias)
        
        # Combinar todos los componentes
        casos_diarios = tendencia + estacionalidad_semanal + estacionalidad_anual + brotes + ruido
        casos_diarios = np.clip(casos_diarios, 0, None).astype(int)
        
        # Crear DataFrame
        df = pd.DataFrame({
            'fecha': fechas,
            'casos_diarios': casos_diarios,
            'dia_semana': fechas.dayofweek,
            'mes': fechas.month,
            'semana_epidemiologica': fechas.isocalendar().week
        })
        
        # Crear variables adicionales
        df['casos_media_movil_7d'] = df['casos_diarios'].rolling(window=7, center=True).mean()
        df['casos_media_movil_30d'] = df['casos_diarios'].rolling(window=30, center=True).mean()
        
        # Calcular crecimiento porcentual
        df['crecimiento_7d'] = df['casos_diarios'].pct_change(periods=7) * 100
        
        # Identificar brotes (casos > percentil 90)
        umbral_brote = df['casos_diarios'].quantile(0.90)
        df['es_brote'] = (df['casos_diarios'] > umbral_brote).astype(int)
        
        print(f"Serie temporal creada: {len(df)} dias de datos")
        print(f"Rango de fechas: {df['fecha'].min().date()} a {df['fecha'].max().date()}")
        print(f"Casos totales: {df['casos_diarios'].sum():,}")
        print(f"Dias identificados como brote: {df['es_brote'].sum()} ({df['es_brote'].mean()*100:.1f}%)")
        print(f"Media movil 7d: {df['casos_media_movil_7d'].mean():.1f} casos/dia")
        
        self.series['original'] = df
        return df
    
    def descomponer_serie_temporal(self, serie=None, periodo=7):
        """
        Descompone una serie temporal en sus componentes
        
        EXPLICACION:
        ------------
        La descomposicion de series temporales separa una serie en:
        1. Tendencia (Trend): Movimiento a largo plazo
        2. Estacionalidad (Seasonal): Patrones que se repiten periodicamente
        3. Residual (Resid): Componente aleatorio no explicado
        
        En epidemiologia, esto permite:
        - Identificar si una enfermedad es estacional
        - Separar brotes reales de variacion normal
        - Ajustar pronosticos por patrones conocidos
        
        Parametros:
        -----------
        serie : pd.Series, optional
            Serie temporal a descomponer (si None, usa serie original)
        periodo : int
            Periodo de estacionalidad (default: 7 dias = semanal)
        
        Retorna:
        --------
        dict : Diccionario con componentes de descomposicion
        """
        if serie is None:
            if 'original' not in self.series:
                print("ERROR: Primero debe cargar datos")
                return None
            serie = self.series['original']['casos_diarios']
        
        print(f"\nDESCOMPOSICION DE SERIE TEMPORAL (periodo={periodo})")
        print("=" * 60)
        
        # Realizar descomposicion aditiva
        # EXPLICACION: Modelo aditivo: Y(t) = Tendencia + Estacionalidad + Residual
        # Es apropiado cuando la magnitud de estacionalidad no cambia con la tendencia
        descomposicion = seasonal_decompose(serie, model='additive', period=periodo)
        
        # Extraer componentes
        tendencia = descomposicion.trend
        estacionalidad = descomposicion.seasonal
        residual = descomposicion.resid
        
        # Calcular estadisticas de cada componente
        stats_tendencia = {
            'media': tendencia.mean(),
            'std': tendencia.std(),
            'pendiente': self._calcular_pendiente_tendencia(tendencia),
            'tipo': self._clasificar_tendencia(tendencia)
        }
        
        stats_estacionalidad = {
            'amplitud': estacionalidad.max() - estacionalidad.min(),
            'fuerza': self._calcular_fuerza_estacionalidad(estacionalidad, serie),
            'periodo_detectado': periodo
        }
        
        stats_residual = {
            'media': residual.mean(),
            'std': residual.std(),
            'normalidad': self._test_normalidad_shapiro(residual.dropna())
        }
        
        # Almacenar resultados
        self.resultados['descomposicion'] = {
            'tendencia': tendencia,
            'estacionalidad': estacionalidad,
            'residual': residual,
            'estadisticas': {
                'tendencia': stats_tendencia,
                'estacionalidad': stats_estacionalidad,
                'residual': stats_residual
            }
        }
        
        # Mostrar interpretacion
        self._interpretar_descomposicion()
        
        return self.resultados['descomposicion']
    
    def _calcular_pendiente_tendencia(self, tendencia):
        """Calcula la pendiente de la tendencia usando regresion lineal"""
        tendencia_limpia = tendencia.dropna()
        if len(tendencia_limpia) < 2:
            return 0
        
        x = np.arange(len(tendencia_limpia))
        pendiente = np.polyfit(x, tendencia_limpia, 1)[0]
        return pendiente
    
    def _clasificar_tendencia(self, tendencia):
        """Clasifica la tendencia en categorias epidemiologicas"""
        pendiente = self._calcular_pendiente_tendencia(tendencia)
        
        if pendiente > 1:
            return "CRECIENTE FUERTE"
        elif pendiente > 0.1:
            return "CRECIENTE LEVE"
        elif pendiente < -1:
            return "DECRECIENTE FUERTE"
        elif pendiente < -0.1:
            return "DECRECIENTE LEVE"
        else:
            return "ESTABLE"
    
    def _calcular_fuerza_estacionalidad(self, estacionalidad, serie_original):
        """Calcula la fuerza de la estacionalidad"""
        var_estacionalidad = np.var(estacionalidad)
        var_total = np.var(serie_original)
        
        if var_total > 0:
            fuerza = var_estacionalidad / var_total
        else:
            fuerza = 0
        
        return fuerza
    
    def _test_normalidad_shapiro(self, datos):
        """Realiza test de normalidad Shapiro-Wilk"""
        from scipy.stats import shapiro
        
        if len(datos) < 3:
            return {'p_value': None, 'es_normal': False}
        
        try:
            stat, p_value = shapiro(datos)
            return {'p_value': p_value, 'es_normal': p_value > 0.05}
        except:
            return {'p_value': None, 'es_normal': False}
    
    def _interpretar_descomposicion(self):
        """Interpreta los resultados de la descomposicion"""
        stats = self.resultados['descomposicion']['estadisticas']
        
        print("\nINTERPRETACION DE LA DESCOMPOSICION:")
        print("-" * 50)
        
        # Interpretar tendencia
        tendencia_info = stats['tendencia']
        print(f"TENDENCIA: {tendencia_info['tipo']}")
        print(f"  Pendiente: {tendencia_info['pendiente']:.3f} casos/dia")
        
        if tendencia_info['pendiente'] > 0:
            print("  IMPLICACION: La enfermedad esta en fase de expansion")
        elif tendencia_info['pendiente'] < 0:
            print("  IMPLICACION: La enfermedad esta en fase de contraccion")
        else:
            print("  IMPLICACION: Situacion estable, sin crecimiento significativo")
        
        # Interpretar estacionalidad
        estacionalidad_info = stats['estacionalidad']
        print(f"\nESTACIONALIDAD: Periodo {estacionalidad_info['periodo_detectado']} dias")
        print(f"  Amplitud: {estacionalidad_info['amplitud']:.1f} casos")
        print(f"  Fuerza: {estacionalidad_info['fuerza']:.3f}")
        
        if estacionalidad_info['fuerza'] > 0.5:
            print("  IMPLICACION: FUERTE ESTACIONALIDAD - patron predecible")
        elif estacionalidad_info['fuerza'] > 0.2:
            print("  IMPLICACION: ESTACIONALIDAD MODERADA - patron discernible")
        else:
            print("  IMPLICACION: DEBIL ESTACIONALIDAD - variacion aleatoria dominante")
        
        # Interpretar residual
        residual_info = stats['residual']
        print(f"\nCOMPONENTE RESIDUAL (ruido):")
        print(f"  Desviacion estandar: {residual_info['std']:.1f} casos")
        
        if residual_info['normalidad']['es_normal']:
            print("  IMPLICACION: Ruido gaussiano - variacion aleatoria normal")
        else:
            print("  IMPLICACION: Ruido no-gaussiano - posibles brotes no explicados")
    
    def visualizar_descomposicion(self):
        """Visualiza la descomposicion de la serie temporal"""
        if 'descomposicion' not in self.resultados:
            print("ERROR: Primero debe ejecutar descomponer_serie_temporal()")
            return
        
        descomp = self.resultados['descomposicion']
        
        fig, axes = plt.subplots(4, 1, figsize=(14, 12))
        
        # 1. Serie original
        if 'original' in self.series:
            serie_original = self.series['original']['casos_diarios']
            axes[0].plot(serie_original.index, serie_original, 'b-', lw=1, alpha=0.7)
            axes[0].set_title('Serie Temporal Original - Casos Diarios')
            axes[0].set_ylabel('Casos')
            axes[0].grid(True, alpha=0.3)
        
        # 2. Tendencia
        axes[1].plot(descomp['tendencia'].index, descomp['tendencia'], 'r-', lw=2)
        axes[1].set_title('Componente de Tendencia')
        axes[1].set_ylabel('Casos')
        axes[1].grid(True, alpha=0.3)
        
        # 3. Estacionalidad
        axes[2].plot(descomp['estacionalidad'].index, descomp['estacionalidad'], 'g-', lw=1)
        axes[2].set_title('Componente de Estacionalidad')
        axes[2].set_ylabel('Casos')
        axes[2].grid(True, alpha=0.3)
        
        # 4. Residual
        axes[3].plot(descomp['residual'].index, descomp['residual'], 'purple', lw=1, alpha=0.7)
        axes[3].axhline(y=0, color='black', linestyle='-', alpha=0.3)
        axes[3].set_title('Componente Residual (Ruido)')
        axes[3].set_ylabel('Casos')
        axes[3].set_xlabel('Fecha')
        axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def test_estacionariedad(self, serie=None):
        """
        Realiza prueba de estacionariedad (Dickey-Fuller aumentada)
        
        EXPLICACION:
        ------------
        Una serie temporal es estacionaria si sus propiedades estadisticas
        (media, varianza, autocorrelacion) no cambian con el tiempo.
        
        En epidemiologia, series no estacionarias pueden indicar:
        - Brotes en desarrollo (cambio en media)
        - Cambios en variabilidad (cambio en varianza)
        - Intervenciones efectivas (cambio en tendencia)
        
        La prueba ADF testea la hipotesis nula de que la serie tiene raiz unitaria
        (es no estacion