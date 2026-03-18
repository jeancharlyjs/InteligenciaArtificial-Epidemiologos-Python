# Modulo 7: Simulacion Monte Carlo en Epidemiologia

## Objetivo del Modulo
Dominar tecnicas de simulacion Monte Carlo para modelar incertidumbre en sistemas epidemiologicos, realizar analisis de sensibilidad y cuantificar riesgos en salud publica mediante metodos estocasticos.

---

## EXPLICACION DEL MODULO

### ¿Que es la simulacion Monte Carlo y por que es importante en epidemiologia?

**DEFINICION:**
La simulacion Monte Carlo es una tecnica computacional que usa muestreo aleatorio
para obtener resultados numericos de problemas complejos donde las soluciones
analiticas son dificiles o imposibles de obtener.

**APLICACIONES EN EPIDEMIOLOGIA:**
1. **Incertidumbre en parametros**: Modelar que pasa si R0 no es exactamente 2.5
2. **Analisis de sensibilidad**: Ver que parametros afectan mas los resultados
3. **Cuantificacion de riesgos**: Calcular probabilidades de brotes graves
4. **Planificacion de escenarios**: Evaluar "que pasaria si..." para intervenciones

**EJEMPLO PRACTICO:**
En lugar de decir "el pico sera de 10,000 casos", decimos:
"Hay un 90% de probabilidad de que el pico este entre 8,000 y 12,000 casos"

### Ventajas sobre modelos deterministicos:
- **Captura incertidumbre**: Muestra rangos, no solo valores puntuales
- **Flexible**: Puede incorporar distribuciones complejas de parametros
- **Intuitivo**: Los resultados son probabilisticos, como en la realidad
- **Robusto**: Funciona incluso con modelos no lineales complejos

---

## 7.1 Fundamentos de la Simulacion Monte Carlo

### Principios y Aplicaciones en Epidemiologia

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

print("SIMULACION MONTE CARLO EN EPIDEMIOLOGIA")
print("=" * 70)

# EXPLICACION: Importamos librerias para simulacion estocastica
# - numpy: Para generacion de numeros aleatorios y muestreo
# - pandas: Para analisis estadistico de resultados
# - matplotlib y seaborn: Para visualizar distribuciones de resultados
# - scipy.stats: Para distribuciones de probabilidad

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("Librerias cargadas para simulacion Monte Carlo")
print("Listo para modelar incertidumbre en sistemas epidemiologicos")
```

---

## 7.2 Simulacion de Brotes Epidemicos Estocasticos

### Sistema de Simulacion Monte Carlo para Modelos SIR

```python
class SimuladorMonteCarloEpidemiologico:
    """
    Sistema de simulacion Monte Carlo para modelos epidemiologicos
    
    Implementa simulaciones estocasticas para cuantificar incertidumbre
    en predicciones epidemiologicas
    """
    
    def __init__(self):
        self.simulaciones = []
        self.resultados_agregados = {}
        self.intervalos_confianza = {}
        
    def simular_brote_sir_estocastico(self, n_simulaciones=1000, 
                                     S0=990, I0=10, R0=0,
                                     beta_mean=0.3, beta_std=0.05,
                                     gamma_mean=0.1, gamma_std=0.02,
                                     dias=100, N=1000):
        """
        Simula multiples brotes SIR con parametros estocasticos
        
        Parametros:
        -----------
        n_simulaciones : int
            Numero de simulaciones Monte Carlo
        S0, I0, R0 : float
            Condiciones iniciales
        beta_mean, beta_std : float
            Media y desviacion estandar de beta (distribucion normal)
        gamma_mean, gamma_std : float
            Media y desviacion estandar de gamma
        dias : int
            Dias a simular
        N : float
            Poblacion total
        """
        print(f"\nSIMULACION MONTE CARLO: BROTE SIR ESTOCASTICO")
        print(f"Simulaciones: {n_simulaciones}, Dias: {dias}")
        print("-" * 60)
        
        # Vector de tiempo
        t = np.linspace(0, dias, dias)
        
        # Almacenar resultados de todas las simulaciones
        todas_S = np.zeros((n_simulaciones, len(t)))
        todas_I = np.zeros((n_simulaciones, len(t)))
        todas_R = np.zeros((n_simulaciones, len(t)))
        
        # Metricas por simulacion
        metricas_simulaciones = []
        
        for i in range(n_simulaciones):
            # Muestrear parametros de distribuciones normales
            beta = np.random.normal(beta_mean, beta_std)
            gamma = np.random.normal(gamma_mean, gamma_std)
            
            # Asegurar parametros positivos
            beta = max(0.01, beta)
            gamma = max(0.01, gamma)
            
            # Simular brote SIR determinista con estos parametros
            S, I, R = self._simular_sir_determinista(S0, I0, R0, beta, gamma, dias, N)
            
            # Almacenar resultados
            todas_S[i, :] = S[:len(t)]
            todas_I[i, :] = I[:len(t)]
            todas_R[i, :] = R[:len(t)]
            
            # Calcular metricas para esta simulacion
            metricas = self._calcular_metricas_simulacion(I, R, t, beta, gamma, N)
            metricas_simulaciones.append(metricas)
            
            # Mostrar progreso cada 100 simulaciones
            if (i + 1) % 100 == 0:
                print(f"  Completadas: {i + 1}/{n_simulaciones} simulaciones")
        
        # Calcular estadisticas agregadas
        resultados = self._calcular_estadisticas_agregadas(
            todas_S, todas_I, todas_R, t, metricas_simulaciones
        )
        
        # Almacenar resultados
        self.simulaciones.append({
            'tipo': 'SIR_estocastico',
            'parametros': {
                'n_simulaciones': n_simulaciones,
                'beta_dist': {'mean': beta_mean, 'std': beta_std},
                'gamma_dist': {'mean': gamma_mean, 'std': gamma_std},
                'condiciones_iniciales': {'S0': S0, 'I0': I0, 'R0': R0},
                'dias': dias,
                'N': N
            },
            'resultados': resultados
        })
        
        return resultados
    
    def _simular_sir_determinista(self, S0, I0, R0, beta, gamma, dias, N):
        """
        Simula un brote SIR determinista usando el metodo de Euler
        
        Parametros:
        -----------
        S0, I0, R0 : float
            Condiciones iniciales
        beta, gamma : float
            Parametros del modelo
        dias : int
            Dias a simular
        N : float
            Poblacion total
        
        Retorna:
        --------
        S, I, R : arrays
            Trayectorias de los compartimentos
        """
        # Paso de tiempo (1 dia)
        dt = 1.0
        
        # Inicializar arrays
        S = np.zeros(dias)
        I = np.zeros(dias)
        R = np.zeros(dias)
        
        # Condiciones iniciales
        S[0] = S0
        I[0] = I0
        R[0] = R0
        
        # Simulacion con metodo de Euler
        for t in range(1, dias):
            # Calcular derivadas
            dS = -beta * S[t-1] * I[t-1] / N
            dI = beta * S[t-1] * I[t-1] / N - gamma * I[t-1]
            dR = gamma * I[t-1]
            
            # Actualizar estados
            S[t] = S[t-1] + dS * dt
            I[t] = I[t-1] + dI * dt
            R[t] = R[t-1] + dR * dt
            
            # Asegurar no negatividad
            S[t] = max(0, S[t])
            I[t] = max(0, I[t])
            R[t] = max(0, R[t])
        
        return S, I, R
    
    def _calcular_metricas_simulacion(self, I, R, t, beta, gamma, N):
        """
        Calcula metricas clave para una simulacion individual
        """
        # Encontrar pico de la epidemia
        idx_pico = np.argmax(I)
        tiempo_pico = t[idx_pico]
        infectados_pico = I[idx_pico]
        
        # Calcular R0
        R0 = beta / gamma
        
        # Total de casos
        total_casos = R[-1] + I[-1]
        
        # Tiempo hasta que I < 1
        if np.any(I < 1):
            idx_fin = np.where(I < 1)[0]
            if len(idx_fin) > 0:
                tiempo_fin = t[idx_fin[0]]
            else:
                tiempo_fin = t[-1]
        else:
            tiempo_fin = t[-1]
        
        return {
            'R0': R0,
            'tiempo_pico': tiempo_pico,
            'infectados_pico': infectados_pico,
            'total_casos': total_casos,
            'fraccion_infectada': total_casos / N,
            'duracion_epidemia': tiempo_fin,
            'beta': beta,
            'gamma': gamma
        }
    
    def _calcular_estadisticas_agregadas(self, todas_S, todas_I, todas_R, t, metricas_simulaciones):
        """
        Calcula estadisticas agregadas de todas las simulaciones
        """
        # Calcular promedios y desviaciones estandar
        S_mean = np.mean(todas_S, axis=0)
        S_std = np.std(todas_S, axis=0)
        
        I_mean = np.mean(todas_I, axis=0)
        I_std = np.std(todas_I, axis=0)
        
        R_mean = np.mean(todas_R, axis=0)
        R_std = np.std(todas_R, axis=0)
        
        # Calcular intervalos de confianza (95%)
        S_ci_lower = np.percentile(todas_S, 2.5, axis=0)
        S_ci_upper = np.percentile(todas_S, 97.5, axis=0)
        
        I_ci_lower = np.percentile(todas_I, 2.5, axis=0)
        I_ci_upper = np.percentile(todas_I, 97.5, axis=0)
        
        R_ci_lower = np.percentile(todas_R, 2.5, axis=0)
        R_ci_upper = np.percentile(todas_R, 97.5, axis=0)
        
        # Estadisticas de las metricas
        metricas_df = pd.DataFrame(metricas_simulaciones)
        estadisticas_metricas = {}
        
        for col in metricas_df.columns:
            estadisticas_metricas[col] = {
                'mean': metricas_df[col].mean(),
                'std': metricas_df[col].std(),
                'median': metricas_df[col].median(),
                'q5': metricas_df[col].quantile(0.05),
                'q95': metricas_df[col].quantile(0.95)
            }
        
        # Calcular probabilidades de eventos
        prob_brote_grave = (metricas_df['total_casos'] > 0.5 * len(t)).mean()
        prob_pico_temprano = (metricas_df['tiempo_pico'] < 30).mean()
        prob_alta_transmision = (metricas_df['R0'] > 2).mean()
        
        return {
            'tiempo': t,
            'S': {'mean': S_mean, 'std': S_std, 'ci_lower': S_ci_lower, 'ci_upper': S_ci_upper},
            'I': {'mean': I_mean, 'std': I_std, 'ci_lower': I_ci_lower, 'ci_upper': I_ci_upper},
            'R': {'mean': R_mean, 'std': R_std, 'ci_lower': R_ci_lower, 'ci_upper': R_ci_upper},
            'estadisticas_metricas': estadisticas_metricas,
            'probabilidades_eventos': {
                'brote_grave': prob_brote_grave,
                'pico_temprano': prob_pico_temprano,
                'alta_transmision': prob_alta_transmision
            },
            'distribuciones': metricas_df
        }
    
    def visualizar_resultados_monte_carlo(self, resultados, titulo="Simulacion Monte Carlo SIR"):
        """
        Visualiza resultados de simulacion Monte Carlo
        """
        t = resultados['tiempo']
        
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        
        # 1. Trayectorias promedio con intervalos de confianza
        axes[0, 0].plot(t, resultados['I']['mean'], 'r-', lw=2, label='Infectados (media)')
        axes[0, 0].fill_between(t, 
                               resultados['I']['ci_lower'], 
                               resultados['I']['ci_upper'], 
                               alpha=0.3, color='red', label='IC 95%')
        axes[0, 0].set_xlabel('Dias')
        axes[0, 0].set_ylabel('Numero de infectados')
        axes[0, 0].set_title('Infectados con Intervalos de Confianza')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Distribucion de R0
        R0_vals = resultados['distribuciones']['R0']
        axes[0, 1].hist(R0_vals, bins=30, density=True, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 1].axvline(R0_vals.mean(), color='red', linestyle='--', lw=2, label=f'Media: {R0_vals.mean():.2f}')
        axes[0, 1].axvline(R0_vals.median(), color='green', linestyle=':', lw=2, label=f'Mediana: {R0_vals.median():.2f}')
        axes[0, 1].set_xlabel('R0')
        axes[0, 1].set_ylabel('Densidad')
        axes[0, 1].set_title('Distribucion de R0')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Distribucion del pico de infectados
        pico_vals = resultados['distribuciones']['infectados_pico']
        axes[0, 2].hist(pico_vals, bins=30, density=True, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[0, 2].axvline(pico_vals.mean(), color='red', linestyle='--', lw=2, label=f'Media: {pico_vals.mean():.0f}')
        axes[0, 2].set_xlabel('Infectados en el pico')
        axes[0, 2].set_ylabel('Densidad')
        axes[0, 2].set_title('Distribucion del Pico de la Epidemia')
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Trayectorias de 50 simulaciones aleatorias
        n_muestras = min(50, len(resultados['distribuciones']))
        indices_muestra = np.random.choice(len(resultados['distribuciones']), n_muestras, replace=False)
        
        for idx in indices_muestra:
            # Aqui necesitariamos almacenar las trayectorias individuales
            # Para simplificar, mostramos solo las metricas
            pass
        
        # En su lugar, mostramos diagrama de caja de metricas clave
        metricas_boxplot = resultados['distribuciones'][['R0', 'tiempo_pico', 'total_casos']]
        axes[1, 0].boxplot([metricas_boxplot['R0'], 
                           metricas_boxplot['tiempo_pico'], 
                           metricas_boxplot['total_casos']],
                          labels=['R0', 'Dia pico', 'Total casos'])
        axes[1, 0].set_ylabel('Valor')
        axes[1, 0].set_title('Distribucion de Metricas Clave')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Correlacion entre R0 y total de casos
        axes[1, 1].scatter(resultados['distribuciones']['R0'], 
                          resultados['distribuciones']['total_casos'],
                          alpha=0.5, s=20)
        axes[1, 1].set_xlabel('R0')
        axes[1, 1].set_ylabel('Total de casos')
        axes[1, 1].set_title('Correlacion: R0 vs Total de Casos')
        
        # Calcular y mostrar coeficiente de correlacion
        corr = np.corrcoef(resultados['distribuciones']['R0'], 
                          resultados['distribuciones']['total_casos'])[0, 1]
        axes[1, 1].text(0.05, 0.95, f'Correlacion: {corr:.3f}', 
                       transform=axes[1, 1].transAxes,
                       fontsize=10, verticalalignment='top',
                       bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Probabilidades de eventos
        eventos = resultados['probabilidades_eventos']
        nombres_eventos = list(eventos.keys())
        probabilidades = list(eventos.values())
        
        bars = axes[1, 2].bar(nombres_eventos, probabilidades, 
                             color=['skyblue', 'lightgreen', 'lightcoral'])
        axes[1, 2].set_ylabel('Probabilidad')
        axes[1, 2].set_title('Probabilidades de Eventos Epidemiologicos')
        axes[1, 2].set_ylim(0, 1)
        
        # Anotar valores en barras
