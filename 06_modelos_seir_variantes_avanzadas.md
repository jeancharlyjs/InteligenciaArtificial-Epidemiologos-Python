# Modulo 6: Modelos SEIR y Variantes Avanzadas

## Objetivo del Modulo
Extender el modelo SIR basico incorporando estados epidemiologicos adicionales (Expuesto, Hospitalizado, etc.) y desarrollar variantes avanzadas para modelar enfermedades con periodos de latencia, inmunidad temporal y estructuras poblacionales complejas.

---

## EXPLICACION DEL MODULO

### ¿Por que necesitamos modelos mas complejos que SIR?

**LIMITACIONES DEL MODELO SIR BASICO:**
1. **No considera periodo de latencia**: Asume que las personas son infecciosas inmediatamente
2. **No diferencia severidad**: Todos los infectados son iguales
3. **No considera hospitalizaciones**: No ayuda a planificar recursos sanitarios
4. **Asume inmunidad permanente**: No modela reinfecciones

**VENTAJAS DE LOS MODELOS AVANZADOS:**
1. **SEIR**: Incluye periodo de latencia (Expuestos)
2. **SEIRS**: Permite perdida de inmunidad
3. **SEIHR**: Incluye hospitalizados
4. **Modelos por edad**: Considera diferentes tasas por grupos etarios

### Aplicaciones en enfermedades reales:
- **COVID-19**: SEIR con periodo de latencia de 5-6 dias
- **Influenza**: SEIRS con inmunidad temporal
- **Ebola**: SEIHR con alta tasa de hospitalizacion
- **Sarampion**: Modelos por edad (mas contagioso en ninos)

---

## 6.1 Fundamentos del Modelo SEIR

### Extensiones del Modelo SIR Clasico

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

print("MODELOS SEIR Y VARIANTES AVANZADAS")
print("=" * 70)

# EXPLICACION: Importamos librerias para modelos epidemiologicos avanzados
# - numpy y scipy: Para resolver ecuaciones diferenciales
# - matplotlib: Para visualizar resultados complejos
# - pandas: Para analizar resultados numericos

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')

print("Librerias cargadas para modelos epidemiologicos avanzados")
print("Listo para implementar SEIR y variantes")
```

---

## 6.2 Modelo SEIR con Periodo de Latencia

### Sistema de Ecuaciones Diferenciales

```python
class ModeloSEIR:
    """
    Implementacion del modelo SEIR con periodo de latencia
    
    S -> E -> I -> R
    Donde:
    - S: Susceptibles
    - E: Expuestos (infectados pero no infecciosos)
    - I: Infectados (infecciosos)
    - R: Recuperados (inmunes)
    """
    
    def __init__(self, nombre_enfermedad="Enfermedad con periodo de latencia"):
        self.nombre = nombre_enfermedad
        self.parametros = {}
        self.resultados = {}
        
    def ecuaciones_seir(self, y, t, beta, sigma, gamma, N):
        """
        Sistema de ecuaciones diferenciales del modelo SEIR
        
        Parametros:
        -----------
        y : array
            [S, E, I, R] - Estados actuales
        t : float
            Tiempo actual
        beta : float
            Tasa de transmision
        sigma : float
            Tasa de progresion de expuesto a infectado (1/periodo_latencia)
        gamma : float
            Tasa de recuperacion
        N : float
            Poblacion total
        
        Ecuaciones:
        -----------
        dS/dt = -β * S * I / N
        dE/dt = β * S * I / N - σ * E
        dI/dt = σ * E - γ * I
        dR/dt = γ * I
        """
        S, E, I, R = y
        
        # Ecuaciones diferenciales
        dSdt = -beta * S * I / N
        dEdt = beta * S * I / N - sigma * E
        dIdt = sigma * E - gamma * I
        dRdt = gamma * I
        
        return [dSdt, dEdt, dIdt, dRdt]
    
    def simular(self, S0, E0, I0, R0, beta, sigma, gamma, dias, N=None):
        """
        Simula la epidemia usando el modelo SEIR
        
        Parametros:
        -----------
        S0 : float
            Susceptibles iniciales
        E0 : float
            Expuestos iniciales
        I0 : float
            Infectados iniciales
        R0 : float
            Recuperados iniciales
        beta : float
            Tasa de transmision
        sigma : float
            Tasa de progresion (1/periodo_latencia)
        gamma : float
            Tasa de recuperacion
        dias : int
            Dias a simular
        N : float, opcional
            Poblacion total
        """
        print(f"\nSIMULACION SEIR: {self.nombre}")
        print("-" * 50)
        
        # Calcular poblacion total si no se proporciona
        if N is None:
            N = S0 + E0 + I0 + R0
        
        # Condiciones iniciales
        y0 = [S0, E0, I0, R0]
        
        # Vector de tiempo
        t = np.linspace(0, dias, dias * 10)
        
        # Resolver ecuaciones diferenciales
        solucion = odeint(self.ecuaciones_seir, y0, t, args=(beta, sigma, gamma, N))
        S, E, I, R = solucion.T
        
        # Calcular metricas importantes
        periodo_latencia = 1 / sigma
        duracion_infecciosa = 1 / gamma
        R0_basico = beta / gamma
        
        # Calcular pico de la epidemia
        idx_pico = np.argmax(I)
        tiempo_pico = t[idx_pico]
        infectados_pico = I[idx_pico]
        
        # Calcular total de casos
        total_casos = E[-1] + I[-1] + R[-1]
        
        # Almacenar resultados
        self.resultados = {
            'tiempo': t,
            'S': S,
            'E': E,
            'I': I,
            'R': R,
            'parametros': {
                'beta': beta,
                'sigma': sigma,
                'gamma': gamma,
                'R0_basico': R0_basico,
                'periodo_latencia': periodo_latencia,
                'duracion_infecciosa': duracion_infecciosa,
                'poblacion_total': N
            },
            'metricas': {
                'tiempo_pico': tiempo_pico,
                'infectados_pico': infectados_pico,
                'total_casos': total_casos,
                'fraccion_infectada': total_casos / N,
                'max_expuestos': np.max(E),
                'tiempo_max_expuestos': t[np.argmax(E)]
            }
        }
        
        # Mostrar resumen
        self._mostrar_resumen_simulacion()
        
        return self.resultados
    
    def _mostrar_resumen_simulacion(self):
        """Muestra resumen de la simulacion"""
        params = self.resultados['parametros']
        metrics = self.resultados['metricas']
        
        print("PARAMETROS DE LA SIMULACION:")
        print(f"   * Beta (tasa transmision): {params['beta']:.3f}")
        print(f"   * Sigma (tasa progresion): {params['sigma']:.3f}")
        print(f"   * Gamma (tasa recuperacion): {params['gamma']:.3f}")
        print(f"   * R0 basico (beta/gamma): {params['R0_basico']:.2f}")
        print(f"   * Periodo de latencia: {params['periodo_latencia']:.1f} dias")
        print(f"   * Duracion infecciosa: {params['duracion_infecciosa']:.1f} dias")
        print(f"   * Poblacion total: {params['poblacion_total']:,.0f}")
        
        print("\nRESULTADOS DE LA SIMULACION:")
        print(f"   * Pico de infectados: {metrics['infectados_pico']:,.0f}")
        print(f"   * Dia del pico: {metrics['tiempo_pico']:.0f}")
        print(f"   * Maximo de expuestos: {metrics['max_expuestos']:,.0f}")
        print(f"   * Total de casos: {metrics['total_casos']:,.0f}")
        print(f"   * Fraccion infectada: {metrics['fraccion_infectada']:.1%}")
        
        # Interpretacion epidemiologica
        print("\nINTERPRETACION EPIDEMIOLOGICA:")
        self._interpretar_resultados()
    
    def _interpretar_resultados(self):
        """Interpreta los resultados desde perspectiva epidemiologica"""
        periodo_latencia = self.resultados['parametros']['periodo_latencia']
        R0 = self.resultados['parametros']['R0_basico']
        
        print(f"   * Periodo de latencia: {periodo_latencia:.1f} dias")
        if periodo_latencia < 3:
            print("     - Enfermedad de progresion rapida")
        elif periodo_latencia < 7:
            print("     - Enfermedad de progresion moderada")
        else:
            print("     - Enfermedad de progresion lenta")
        
        print(f"   * R0 = {R0:.2f}")
        if R0 < 1:
            print("     - Enfermedad no epidemica")
        elif R0 < 2:
            print("     - Propagacion lenta")
        elif R0 < 4:
            print("     - Propagacion moderada")
        else:
            print("     - Propagacion rapida")
    
    def visualizar_simulacion(self, titulo=None):
        """Visualiza los resultados de la simulacion"""
        if not self.resultados:
            print("No hay resultados para visualizar")
            return
        
        t = self.resultados['tiempo']
        S = self.resultados['S']
        E = self.resultados['E']
        I = self.resultados['I']
        R = self.resultados['R']
        params = self.resultados['parametros']
        metrics = self.resultados['metricas']
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Evolucion de compartimentos
        axes[0, 0].plot(t, S, 'b-', lw=2, label='Susceptibles (S)')
        axes[0, 0].plot(t, E, 'orange', lw=2, label='Expuestos (E)')
        axes[0, 0].plot(t, I, 'r-', lw=2, label='Infectados (I)')
        axes[0, 0].plot(t, R, 'g-', lw=2, label='Recuperados (R)')
        axes[0, 0].set_xlabel('Dias')
        axes[0, 0].set_ylabel('Numero de personas')
        axes[0, 0].set_title('Evolucion de los Compartimentos SEIR')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Marcar picos
        axes[0, 0].axvline(metrics['tiempo_pico'], color='black', linestyle='--', alpha=0.5)
        axes[0, 0].axvline(metrics['tiempo_max_expuestos'], color='orange', linestyle=':', alpha=0.5)
        
        # 2. Comparacion SIR vs SEIR (infectados)
        # Para comparar, necesitamos simular SIR con mismos parametros
        from scipy.integrate import odeint
        
        def ecuaciones_sir(y, t, beta, gamma, N):
            S, I, R = y
            dSdt = -beta * S * I / N
            dIdt = beta * S * I / N - gamma * I
            dRdt = gamma * I
            return [dSdt, dIdt, dRdt]
        
        # Condiciones iniciales para SIR
        S0_sir = S[0]
        I0_sir = I[0] + E[0]  # Sumar expuestos como infectados iniciales
        R0_sir = R[0]
        N_sir = params['poblacion_total']
        
        y0_sir = [S0_sir, I0_sir, R0_sir]
        sol_sir = odeint(ecuaciones_sir, y0_sir, t, args=(params['beta'], params['gamma'], N_sir))
        S_sir, I_sir, R_sir = sol_sir.T
        
        axes[0, 1].plot(t, I, 'r-', lw=2, label='SEIR (Infectados)')
        axes[0, 1].plot(t, I_sir, 'r--', lw=2, alpha=0.7, label='SIR (Infectados)')
        axes[0, 1].plot(t, E, 'orange', lw=2, label='SEIR (Expuestos)')
        axes[0, 1].set_xlabel('Dias')
        axes[0, 1].set_ylabel('Numero de personas')
        axes[0, 1].set_title('Comparacion SEIR vs SIR')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Nuevos casos diarios
        nuevos_casos = np.gradient(I, t) + params['gamma'] * I
        axes[1, 0].plot(t, nuevos_casos, 'darkred', lw=2)
        axes[1, 0].fill_between(t, 0, nuevos_casos, alpha=0.3, color='darkred')
        axes[1, 0].set_xlabel('Dias')
        axes[1, 0].set_ylabel('Nuevos casos por dia')
        axes[1, 0].set_title('Incidencia Diaria')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Diagrama de fase E-I
        axes[1, 1].plot(E/params['poblacion_total'], I/params['poblacion_total'], 'purple', lw=2)
        axes[1, 1].scatter(E[0]/params['poblacion_total'], I[0]/params['poblacion_total'], 
                          color='green', s=100, zorder=5, label='Inicio')
        axes[1, 1].scatter(E[-1]/params['poblacion_total'], I[-1]/params['poblacion_total'], 
                          color='red', s=100, zorder=5, label='Final')
        axes[1, 1].set_xlabel('Fraccion Expuesta (E/N)')
        axes[1, 1].set_ylabel('Fraccion Infectada (I/N)')
        axes[1, 1].set_title('Diagrama de Fase E-I')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # Titulo general
        if titulo is None:
            titulo = f'Modelo SEIR: {self.nombre} (R0={params["R0_basico"]:.2f}, Latencia={1/params["sigma"]:.1f}d)'
        plt.suptitle(titulo, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()

# Ejemplo de uso del modelo SEIR
print("\nEJEMPLO: MODELO SEIR PARA ENFERMEDAD CON PERIODO DE LATENCIA")
print("=" * 70)

# Crear modelo SEIR para una enfermedad con periodo de latencia
modelo_seir = ModeloSEIR("Influenza (periodo de latencia: 2 dias)")

# Parametros tipicos para influenza
# beta: tasa de transmision
# sigma: 1/periodo_latencia (2 dias)
# gamma: 1/duracion_infecciosa (5 dias)
resultados_seir = modelo_seir.simular(
    S0=9990,      # 9990 susceptibles
    E0=5,         # 5 expuestos
    I0=5,         # 5 infectados
    R0=0,         # 0 recuperados
    beta=0.4,     # tasa de transmision
    sigma=0.5,    # 1/2 = 2 dias de latencia
    gamma=0.2,    # 1/5 = 5 dias infecciosos
    dias=150,     # 150 dias de simulacion
    N=10000       # poblacion total
)

# Visualizar resultados
modelo_seir.visualizar_simulacion()
```

---

## 6.3 Modelo SEIR con Estructura por Edad

### Modelo con Compartimentos por Grupos de Edad

```python
class ModeloSEIRPorEdad:
    """
    Modelo SEIR con estructura por grupos de edad
    
    Considera diferentes tasas de contacto y severidad por edad
    """
    
    def __init__(self, grupos_edad):
        """
        Inicializa el modelo con grupos de edad
        
        Parametros:
        -----------
        grupos_edad : list
            Lista de nombres de grupos de edad
        """
        self.grupos_edad = grupos_edad
        self.n_grupos = len(grupos_edad)
        self.matriz_contacto = None
        self.parametros = {}
        
    def configurar_matriz_contacto(self, matriz):
        """
        Configura la matriz de contacto entre grupos de edad
        
        Parametros:
        -----------
        matriz : array 2D
            Matriz n_grupos x n_grupos con tasas de contacto
        """
        if matriz.shape != (self.n_grupos, self.n_grupos):
            raise ValueError(f"Matriz debe ser {self.n_grupos}x{self.n_grupos}")
        
        self.matriz_contacto = matriz
        print(f"Matriz de contacto configurada para {self.n_grupos} grupos de edad")
        
    def ecuaciones_seir_edad(self, y, t, beta, sigma, gamma, poblaciones):
        """
        Sistema de ecuaciones para modelo SEIR por edad
        
        Parametros:
        -----------
        y : array
