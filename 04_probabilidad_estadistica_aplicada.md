# Modulo 4: Probabilidad y Estadistica Aplicada a Epidemiologia

## Objetivo del Modulo
Dominar los conceptos fundamentales de probabilidad y estadistica necesarios para el analisis epidemiologico, incluyendo distribuciones de probabilidad, inferencia estadistica y pruebas de hipotesis aplicadas a problemas de salud publica.

---

## 4.1 Fundamentos de Probabilidad en Epidemiologia

### Importancia de la Probabilidad en Salud Publica

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

print("PROBABILIDAD Y ESTADISTICA APLICADA A EPIDEMIOLOGIA")
print("=" * 70)

# EXPLICACION: Importamos las librerias esenciales para probabilidad y estadistica
# - numpy: Para generacion de numeros aleatorios y calculos estadisticos
# - pandas: Para manipulacion de datos y calculos descriptivos
# - matplotlib y seaborn: Para visualizacion de distribuciones
# - scipy.stats: Para distribuciones de probabilidad y pruebas estadisticas
# - warnings: Para suprimir advertencias no criticas

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("Librerias cargadas correctamente para analisis probabilistico")
print("Listo para modelar fenomenos epidemiologicos con distribuciones de probabilidad")
```

---

## 🎲 4.2 Distribuciones de Probabilidad en Epidemiología

### Sistema de Modelado Probabilístico Epidemiológico
```python
class ModeladorProbabilisticoEpidemiologico:
    """
    Sistema para modelar fenomenos epidemiologicos usando distribuciones de probabilidad
    
    EXPLICACION:
    ------------
    En epidemiologia, usamos distribuciones de probabilidad para:
    1. Modelar la ocurrencia de enfermedades y brotes
    2. Estimar riesgos y probabilidades de contagio
    3. Planificar recursos sanitarios basados en probabilidades
    4. Realizar inferencias estadisticas sobre poblaciones
    
    Esta clase implementa las distribuciones mas comunes en epidemiologia:
    
    1. DISTRIBUCION DE POISSON: Para eventos raros (casos de enfermedad rara)
    2. DISTRIBUCION BINOMIAL: Para ensayos de si/no (positivo/negativo en prueba)
    3. DISTRIBUCION NORMAL: Para variables continuas (edad, presion arterial)
    4. DISTRIBUCION EXPONENCIAL: Para tiempos entre eventos (tiempo entre contagios)
    5. DISTRIBUCION GAMMA: Para tiempos de incubacion y duracion de enfermedad
    
    Cada distribucion se presenta con aplicaciones practicas en salud publica.
    """
    
    def __init__(self):
        """
        Inicializa el modelador probabilistico epidemiologico
        
        EXPLICACION:
        ------------
        Configuramos las estructuras para almacenar:
        - self.distribuciones: Resultados de cada distribucion modelada
        - self.resultados: Aplicaciones epidemiologicas de los modelos
        - self.visualizaciones: Graficos y figuras generadas
        """
        self.distribuciones = {}  # Almacena resultados de distribuciones
        self.resultados = {}      # Almacena aplicaciones epidemiologicas
        self.visualizaciones = {} # Almacena graficos generados
        
        print("Modelador Probabilistico Epidemiologico inicializado")
        print("Listo para modelar fenomenos de salud con distribuciones de probabilidad")
        
    def distribucion_poisson(self, tasa_lambda, n_muestras=1000):
        """
        Distribucion de Poisson para eventos raros en epidemiologia
        
        EXPLICACION:
        ------------
        La distribucion de Poisson modela la probabilidad de que ocurra
        un numero especifico de eventos en un intervalo fijo de tiempo o espacio,
        cuando estos eventos ocurren con una tasa conocida y son independientes.
        
        CARACTERISTICAS:
        - Media = Varianza = λ (lambda)
        - Asimetria positiva (sesgo a la derecha)
        - Aproxima a normal cuando λ es grande (>20)
        
        APLICACIONES EN EPIDEMIOLOGIA:
        1. Numero de casos de una enfermedad rara en un hospital por mes
        2. Numero de mutaciones geneticas en una poblacion
        3. Numero de eventos adversos a medicamentos
        4. Numero de brotes detectados en un sistema de vigilancia
        
        EJEMPLO PRACTICO:
        Si en un hospital se esperan 5 casos de meningitis por mes (λ=5),
        ¿cual es la probabilidad de observar 10 casos en un mes?
        
        Parametros:
        -----------
        tasa_lambda : float
            Tasa promedio de ocurrencia (λ) - numero esperado de eventos
        n_muestras : int
            Numero de muestras a generar para simulacion
        
        Retorna:
        --------
        dict : Resultados completos del modelo de Poisson
        """
        print(f"\nDISTRIBUCION DE POISSON (λ = {tasa_lambda})")
        print("=" * 60)
        print("OBJETIVO: Modelar probabilidad de eventos raros en epidemiologia")
        print(f"EJEMPLO: Casos esperados por periodo: {tasa_lambda}")
        print("-" * 60)
        
        # GENERACION: Muestras aleatorias de la distribucion
        # EXPLICACION: Simulamos lo que podriamos observar en la realidad
        print(f"  • Generando {n_muestras} muestras aleatorias...")
        muestras = np.random.poisson(tasa_lambda, n_muestras)
        
        # ESTADISTICAS: Calcular metricas descriptivas
        # EXPLICACION: Comparamos con las propiedades teoricas de Poisson
        print(f"  • Calculando estadisticas muestrales...")
        media = np.mean(muestras)
        varianza = np.var(muestras)
        moda = stats.mode(muestras)[0][0]
        
        # PROBABILIDADES TEORICAS: Calcular usando formula de Poisson
        # EXPLICACION: PMF = Probability Mass Function (funcion de masa de probabilidad)
        print(f"  • Calculando probabilidades teoricas...")
        x_vals = np.arange(0, int(tasa_lambda * 3) + 1)  # Valores de x a evaluar
        prob_teoricas = stats.poisson.pmf(x_vals, tasa_lambda)
        
        # APLICACION EPIDEMIOLOGICA: Probabilidad de brote
        # EXPLICACION: Definimos brote como numero de casos > 2*λ
        # Esto representa una desviacion significativa de lo esperado
        print(f"  • Calculando probabilidad de brote...")
        umbral_brote = tasa_lambda * 2
        prob_brote = 1 - stats.poisson.cdf(umbral_brote, tasa_lambda)
        
        # COMPILACION: Resultados completos
        resultados = {
            'distribucion': 'Poisson',
            'parametros': {
                'lambda': tasa_lambda,
                'interpretacion': f'Se esperan {tasa_lambda} casos por periodo'
            },
            'estadisticas_muestrales': {
                'media': media,
                'varianza': varianza,
                'moda': moda,
                'asimetria': stats.skew(muestras),
                'curtosis': stats.kurtosis(muestras),
                'propiedad_poisson': {
                    'media_igual_varianza': abs(media - varianza) < 0.1,
                    'diferencia': abs(media - varianza)
                }
            },
            'probabilidades_teoricas': {
                'x': x_vals.tolist(),
                'p(x)': prob_teoricas.tolist(),
                'explicacion': f'Probabilidad de observar exactamente x casos'
            },
            'aplicacion_epidemiologica': {
                'umbral_brote': umbral_brote,
                'probabilidad_brote': prob_brote,
                'interpretacion': self._interpretar_probabilidad_brote(prob_brote),
                'recomendacion_vigilancia': self._recomendar_vigilancia_poisson(prob_brote, tasa_lambda)
            }
        }
        
        # Visualización
        self._visualizar_distribucion_poisson(muestras, tasa_lambda, x_vals, prob_teoricas)
        
        self.distribuciones['poisson'] = resultados
        return resultados
    
    def _interpretar_probabilidad_brote(self, prob_brote):
        """Interpreta la probabilidad de brote"""
        if prob_brote < 0.01:
            return "RIESGO MUY BAJO - Situación controlada"
        elif prob_brote < 0.05:
            return "RIESGO BAJO - Vigilancia rutinaria"
        elif prob_brote < 0.10:
            return "RIESGO MODERADO - Aumentar vigilancia"
        elif prob_brote < 0.20:
            return "RIESGO ALTO - Preparar respuesta"
        else:
            return "RIESGO MUY ALTO - Acción inmediata requerida"
    
    def _visualizar_distribucion_poisson(self, muestras, lambda_val, x_vals, prob_teoricas):
        """Visualiza distribución de Poisson"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histograma de muestras
        axes[0].hist(muestras, bins=30, density=True, alpha=0.7, 
                    color='skyblue', edgecolor='black')
        axes[0].plot(x_vals, prob_teoricas, 'r-', lw=2, label='Teórica')
        axes[0].axvline(lambda_val, color='green', linestyle='--', 
                       label=f'λ = {lambda_val}')
        axes[0].set_xlabel('Número de Casos')
        axes[0].set_ylabel('Densidad de Probabilidad')
        axes[0].set_title('Distribución de Poisson - Muestras vs Teórica')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Función de masa de probabilidad
        axes[1].bar(x_vals, prob_teoricas, alpha=0.7, color='lightcoral')
        axes[1].set_xlabel('Número de Casos (k)')
        axes[1].set_ylabel('P(X = k)')
        axes[1].set_title('Función de Masa de Probabilidad (PMF)')
        
        # Añadir probabilidades en barras
        for x, p in zip(x_vals[:10], prob_teoricas[:10]):
            if p > 0.01:
                axes[1].text(x, p + 0.005, f'{p:.3f}', 
                           ha='center', va='bottom', fontsize=8)
        
        plt.suptitle(f'Distribución de Poisson en Epidemiología (λ = {lambda_val})', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def distribucion_binomial(self, n_ensayos, prob_exito, n_muestras=1000):
        """
        Distribución Binomial para ensayos independientes
        
        Aplicaciones:
        - Número de éxitos en n ensayos (ej: pruebas positivas)
        - Eficacia de vacunas
        - Resultados de tratamiento
        
        Parámetros:
        -----------
        n_ensayos : int
            Número de ensayos (ej: personas en estudio)
        prob_exito : float
            Probabilidad de éxito en cada ensayo (0-1)
        n_muestras : int
            Número de muestras a generar
        """
        print(f"\n📊 DISTRIBUCIÓN BINOMIAL (n = {n_ensayos}, p = {prob_exito})")
        print("-" * 50)
        
        # Generar muestras
        muestras = np.random.binomial(n_ensayos, prob_exito, n_muestras)
        
        # Estadísticas
        media = np.mean(muestras)
        varianza = np.var(muestras)
        moda = stats.mode(muestras)[0][0]
        
        # Probabilidades teóricas
        x_vals = np.arange(0, n_ensayos + 1)
        prob_teoricas = stats.binom.pmf(x_vals, n_ensayos, prob_exito)
        
        # Aplicación epidemiológica: eficacia mínima requerida
        # Ej: al menos 80% de eficacia
        eficacia_minima = 0.8
        exitos_minimos = int(n_ensayos * eficacia_minima)
        prob_eficacia_suficiente = 1 - stats.binom.cdf(exitos_minimos - 1, n_ensayos, prob_exito)
        
        resultados = {
            'distribucion': 'Binomial',
            'parametros': {'n': n_ensayos, 'p': prob_exito},
            'estadisticas_muestrales': {
                'media': media,
                'varianza': varianza,
                'moda': moda,
                'eficacia_observada': media / n_ensayos
            },
            'aplicacion_epidemiologica': {
                'eficacia_minima_requerida': eficacia_minima,
                'exitos_minimos': exitos_minimos,
                'probabilidad_eficacia_suficiente': prob_eficacia_suficiente,
                'interpretacion': self._interpretar_eficacia_vacuna(prob_eficacia_suficiente)
            }
        }
        
        # Visualización
        self._visualizar_distribucion_binomial(muestras, n_ensayos, prob_exito, 
                                              x_vals, prob_teoricas)
        
        self.distribuciones['binomial'] = resultados
        return resultados
    
    def _interpretar_eficacia_vacuna(self, prob_eficacia):
        """Interpreta la probabilidad de eficacia suficiente"""
        if prob_eficacia >= 0.95:
            return "EFICACIA CONFIRMADA - Alta confianza"
        elif prob_eficacia >= 0.90:
            return "EFICACIA PROBABLE - Buena evidencia"
        elif prob_eficacia >= 0.80:
            return "EFICACIA POSIBLE - Evidencia moderada"
        elif prob_eficacia >= 0.50:
            return "EFICACIA INCIERTA - Evidencia débil"
        else:
            return "EFICACIA IMPROBABLE - Revisar diseño"
    
    def _visualizar_distribucion_binomial(self, muestras, n, p, x_vals, prob_teoricas):
        """Visualiza distribución Binomial"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histograma de muestras
        axes[0].hist(muestras, bins=min(30, n), density=True, alpha=0.7,
                    color='lightgreen', edgecolor='black')
        axes[0].plot(x_vals, prob_teoricas, 'r-', lw=2, label='Teórica')
        axes[0].axvline(n * p, color='blue', linestyle='--',
                       label=f'E[X] = {n*p:.1f}')
        axes[0].set_xlabel('Número de Éxitos')
        axes[0].set_ylabel('Densidad de Probabilidad')
        axes[0].set_title('Distribución Binomial - Muestras vs Teórica')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Función de masa de probabilidad
        axes[1].bar(x_vals, prob_teoricas, alpha=0.7, color='orange')
        axes[1].set_xlabel('Número de Éxitos (k)')
        axes[1].set_ylabel('P(X = k)')
        axes[1].set_title('Función de Masa de Probabilidad (PMF)')
        
        # Resaltar región de eficacia suficiente
        eficacia_minima = 0.8
        k_min = int(n * eficacia_minima)
        if k_min <= n:
            # Colorear barras de eficacia suficiente
            for i, (x, prob) in enumerate(zip(x_vals, prob_teoricas)):
                if x >= k_min:
                    axes[1].patches[i].set_facecolor('red')
                    axes[1].patches[i].set_alpha(0.7)
            
            axes[1].axvline(k_min, color='red', linestyle='--',
                          label=f'Eficacia ≥ {eficacia_minima*100:.0f}%')
            axes[1].legend()
        
        plt.suptitle(f'Distribución Binomial en Estudios de Vacunas (n={n}, p={p})',
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def distribucion_normal(self, media, desviacion, n_muestras=1000):
        """
        Distribución Normal para variables continuas
        
        Aplicaciones:
        - Edad de los pacientes
        - Tiempos de incubación
        - Valores de laboratorio
        - Errores de medición
        
        Parámetros:
        -----------
        media : float
            Media de la distribución
        desviacion : float
            Desviación estándar
        n_muestras : int
            Número de muestras a generar
        """
        print(f"\n📐 DISTRIBUCIÓN NORMAL (μ = {media}, σ = {desviacion})")
        print("-" * 50)
        
        # Generar muestras
        muestras = np.random.normal(media, desviacion, n_muestras)
        
        # Estadísticas
        media_muestral = np.mean(muestras)
        desviacion_muestral = np.std(muestras)
        asimetria = stats.skew(muestras)
        curtosis = stats.kurtosis(muestras)
        
        # Aplicación epidemiológica: rangos de normalidad
        # Para valores de laboratorio (ej: temperatura)
        rango_normal = {
            'inferior': media - 2 * desviacion,
            'superior': media + 2 * desviacion
        }
        
        # Porcentaje dentro del rango normal (95% teórico)
        dentro_rango = np.sum((muestras >= rango_normal['inferior']) & 
                             (muestras <= rango_normal['superior']))
        porcentaje_dentro_rango = (dentro_rango / n_muestras) * 100
        
        # Valores extremos (fuera de 3σ)
        extremos_inferior = np.sum(muestras < media - 3 * desviacion)
        extremos_superior = np.sum(muestras > media + 3 * desviacion)
        
        resultados = {
            'distribucion': 'Normal',
            'parametros': {'mu': media, 'sigma': desviacion},
            'estadisticas_muestrales': {
                'media': media_muestral,
                'desviacion_estandar': desviacion_muestral,
                'asimetria': asimetria,
                'curtosis': curtosis
            },
            'aplicacion_epidemiologica': {
                'rango_normal_2sigma': rango_normal,
                'porcentaje_dentro_rango': porcentaje_dentro_rango,
                'valores_extremos_3sigma': {
                    'inferior': extremos_inferior,
                    'superior': extremos_superior,
                    'total': extremos_inferior + extremos_superior
                },
                'interpretacion': self._interpretar_valores_extremos(
                    extremos_inferior + extremos_superior, n_muestras)
            }
        }
        
        # Visualización
        self._visualizar_distribucion_normal(muestras, media, desviacion, rango_normal)
        
        self.distribuciones['normal'] = resultados
        return resultados
    
    def _interpretar_valores_extremos(self, n_extremos, n_total):
        """Interpreta la presencia de valores extremos"""
        proporcion = n_extremos / n_total
        esperado = 0.0027  # 0.27% para distribución normal perfecta
        
        if proporcion <= esperado * 1.5:
            return "DISTRIBUCIÓN NORMAL - Valores extremos dentro de lo esperado"
        elif proporcion <= esperado * 3:
            return "LEVE DESVIACIÓN - Algunos valores atípicos"
        elif proporcion <= esperado * 5:
            return "DESVIACIÓN MODERADA - Valores atípicos significativos"
        else:
            return "FUERTE DESVIACIÓN - Distribución no normal"
    
    def _visualizar_distribucion_normal(self, muestras, media, desviacion, rango_normal):
        """Visualiza distribución Normal"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histograma con curva normal
        x = np.linspace(media - 4*desviacion, media + 4*desviacion, 1000)
        pdf = stats.norm.pdf(x, media, desviacion)
        
        axes[0].hist(muestras, bins=30, density=True, alpha=0.7,
                    color='lightblue', edgecolor='black', label='Muestras')
        axes[0].plot(x, pdf, 'r-', lw=2, label='Teórica')
        
        # Sombrear rango normal (2σ)
        x_fill = np.linspace(rango_normal['inferior'], rango_normal['superior'], 100)
        pdf_fill = stats.norm.pdf(x_fill, media, desviacion)
        axes[0].fill_between(x_fill, pdf_fill, alpha=0.3, color='green',
                           label