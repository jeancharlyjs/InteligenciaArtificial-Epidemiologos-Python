# Modulo 5: Modelos SIR - Fundamentos de Modelacion Epidemiologica

## Objetivo del Modulo
Comprender y aplicar el modelo SIR (Susceptible-Infectado-Recuperado) como base fundamental de la modelacion matematica de epidemias, incluyendo la derivacion de ecuaciones, simulacion numerica y analisis de parametros clave como R0.

---

## 5.1 Fundamentos del Modelo SIR

### Derivacion Matematica del Modelo

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import odeint
import warnings
warnings.filterwarnings('ignore')

print("MODELOS SIR - FUNDAMENTOS DE MODELACION EPIDEMIOLOGICA")
print("=" * 70)

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
```

---

## 5.2 Implementacion del Modelo SIR en Python

### Sistema de Simulacion Epidemiologica

```python
class ModeloSIR:
    """
    Implementacion completa del modelo SIR para simulacion de epidemias
    
    S -> I -> R
    Donde:
    - S: Susceptibles (poblacion en riesgo)
    - I: Infectados (poblacion infecciosa)
    - R: Recuperados (poblacion inmune)
    """
    
    def __init__(self, nombre_enfermedad="Enfermedad infecciosa"):
        self.nombre = nombre_enfermedad
        self.parametros = {}
        self.resultados = {}
        self.historial_simulaciones = []
        
    def ecuaciones_sir(self, y, t, beta, gamma, N):
        """
        Sistema de ecuaciones diferenciales del modelo SIR
        
        EXPLICACION:
        ------------
        Estas ecuaciones describen como cambian las poblaciones
        S, I y R con el tiempo durante una epidemia.
        
        Parametros:
        -----------
        y : array
            [S, I, R] - Estados actuales
        t : float
            Tiempo actual
        beta : float
            Tasa de transmision (contactos efectivos por persona por tiempo)
        gamma : float
            Tasa de recuperacion (1/duracion_infeccion)
        N : float
            Poblacion total
        
        Ecuaciones:
        -----------
        dS/dt = -β * S * I / N
        dI/dt = β * S * I / N - γ * I
        dR/dt = γ * I
        """
        S, I, R = y
        
        # Ecuaciones diferenciales
        dSdt = -beta * S * I / N
        dIdt = beta * S * I / N - gamma * I
        dRdt = gamma * I
        
        return [dSdt, dIdt, dRdt]
    
    def simular(self, S0, I0, R0, beta, gamma, dias, N=None):
        """
        Simula una epidemia usando el modelo SIR
        
        EXPLICACION:
        ------------
        Esta funcion integra las ecuaciones diferenciales del modelo SIR
        para predecir la evolucion de la epidemia a lo largo del tiempo.
        
        Parametros:
        -----------
        S0 : float
            Numero inicial de susceptibles
        I0 : float
            Numero inicial de infectados
        R0 : float
            Numero inicial de recuperados
        beta : float
            Tasa de transmision
        gamma : float
            Tasa de recuperacion
        dias : int
            Numero de dias a simular
        N : float, optional
            Poblacion total (si es None, se calcula como S0 + I0 + R0)
        
        Retorna:
        --------
        dict : Diccionario con todos los resultados de la simulacion
        """
        print(f"\nSIMULACION SIR: {self.nombre}")
        print("-" * 50)
        
        # CALCULO: Poblacion total si no se proporciona
        if N is None:
            N = S0 + I0 + R0
            print(f"Poblacion total calculada: {N:,.0f}")
        
        # VERIFICACION: Validar que la poblacion sea consistente
        if abs((S0 + I0 + R0) - N) > 1:
            print(f"ADVERTENCIA: S0+I0+R0 ({S0+I0+R0:,.0f}) != N ({N:,.0f})")
        
        # CONFIGURACION: Condiciones iniciales
        y0 = [S0, I0, R0]
        
        # CONFIGURACION: Vector de tiempo para la integracion
        # Usamos mas puntos para mayor precision en la integracion
        t = np.linspace(0, dias, dias * 10)
        
        print(f"Condiciones iniciales: S={S0:,.0f}, I={I0:,.0f}, R={R0:,.0f}")
        print(f"Parametros: beta={beta:.3f}, gamma={gamma:.3f}")
        print(f"Duracion de simulacion: {dias} dias")
        
        # INTEGRACION: Resolver ecuaciones diferenciales
        # odeint integra numericamente las ecuaciones desde t=0 hasta t=dias
        solucion = odeint(self.ecuaciones_sir, y0, t, args=(beta, gamma, N))
        
        # EXTRACCION: Separar resultados por compartimento
        S, I, R = solucion.T
        
        # CALCULO: Numero reproductivo basico (R0)
        R0_basico = beta / gamma
        
        # CALCULO: Duracion infecciosa promedio
        duracion_infecciosa = 1 / gamma
        
        # CALCULO: R efectivo a lo largo del tiempo
        # R_efectivo = R0_basico * (S/N)
        # EXPLICACION: A medida que hay menos susceptibles,
        # cada infectado genera menos nuevos casos
        R_efectivo = R0_basico * (S / N)
        
        # CALCULO: Pico de la epidemia
        idx_pico = np.argmax(I)  # Indice donde I es maximo
        pico_epidemia = {
            'tiempo': t[idx_pico],
            'infectados': I[idx_pico],
            'indice': idx_pico
        }
        
        # CALCULO: Total de personas que se infectaron
        total_infectados = R[-1] + I[-1]
        
        # ALMACENAMIENTO: Guardar todos los resultados
        self.resultados = {
            'tiempo': t,
            'S': S,
            'I': I,
            'R': R,
            'parametros': {
                'beta': beta,
                'gamma': gamma,
                'R0_basico': R0_basico,
                'duracion_infecciosa': duracion_infecciosa,
                'poblacion_total': N
            },
            'metricas': {
                'R0_efectivo_inicial': R_efectivo[0],
                'R0_efectivo_final': R_efectivo[-1],
                'pico_epidemia': pico_epidemia,
                'total_infectados': total_infectados,
                'fraccion_infectada': total_infectados / N,
                'tiempo_pico': t[idx_pico],
                'infectados_pico': I[idx_pico]
            }
        }
        
        # HISTORIAL: Guardar esta simulacion en el historial
        self.historial_simulaciones.append(self.resultados.copy())
        
        # VISUALIZACION: Mostrar resumen de la simulacion
        self._mostrar_resumen_simulacion()
        
        return self.resultados
    
    def _mostrar_resumen_simulacion(self):
        """
        Muestra un resumen detallado de los resultados de la simulacion
        
        EXPLICACION:
        ------------
        Esta funcion presenta los parametros usados y los resultados
        obtenidos en un formato facil de entender, con interpretacion
        epidemiologica.
        """
        params = self.resultados['parametros']
        metrics = self.resultados['metricas']
        
        print("\nRESUMEN DE LA SIMULACION")
        print("=" * 50)
        
        print("PARAMETROS UTILIZADOS:")
        print(f"   * Beta (tasa de transmision): {params['beta']:.3f}")
        print(f"   * Gamma (tasa de recuperacion): {params['gamma']:.3f}")
        print(f"   * R0 basico (beta/gamma): {params['R0_basico']:.2f}")
        print(f"   * Duracion infecciosa promedio: {params['duracion_infecciosa']:.1f} dias")
        print(f"   * Poblacion total: {params['poblacion_total']:,.0f}")
        
        print("\nRESULTADOS OBTENIDOS:")
        print(f"   * R efectivo inicial: {metrics['R0_efectivo_inicial']:.2f}")
        print(f"   * R efectivo final: {metrics['R0_efectivo_final']:.2f}")
        print(f"   * Pico de infectados: {metrics['infectados_pico']:,.0f}")
        print(f"   * Dia del pico: {metrics['tiempo_pico']:.0f}")
        print(f"   * Total de personas infectadas: {metrics['total_infectados']:,.0f}")
        print(f"   * Fraccion de la poblacion infectada: {metrics['fraccion_infectada']:.1%}")
        
        # INTERPRETACION: Analisis epidemiologico de los resultados
        print("\nINTERPRETACION EPIDEMIOLOGICA:")
        self._interpretar_resultados()
    
    def _interpretar_resultados(self):
        """
        Interpreta los resultados desde una perspectiva epidemiologica
        
        EXPLICACION:
        ------------
        Esta funcion analiza los resultados numericos y proporciona
        interpretaciones cualitativas sobre la severidad y evolucion
        de la epidemia.
        """
        R0 = self.resultados['parametros']['R0_basico']
        fraccion_infectada = self.resultados['metricas']['fraccion_infectada']
        
        print(f"   * R0 = {R0:.2f}: ", end="")
        if R0 < 1:
            print("La enfermedad desaparecera (no es epidemica)")
        elif R0 < 1.5:
            print("Propagacion lenta (epidemia leve)")
        elif R0 < 3:
            print("Propagacion moderada (epidemia tipica)")
        else:
            print("Propagacion rapida (epidemia grave)")
        
        # CALCULO: Inmunidad de rebaño teorica
        if R0 > 1:
            umbral_inmunidad = 1 - 1/R0
            print(f"   * Inmunidad de rebaño teorica: {umbral_inmunidad:.1%}")
        else:
            print("   * No se aplica inmunidad de rebaño (R0 < 1)")
        
        print(f"   * Inmunidad alcanzada en la simulacion: {fraccion_infectada:.1%}")
        
        # EVALUACION: Comparacion con umbral de inmunidad de rebaño
        if R0 > 1:
            umbral_inmunidad = 1 - 1/R0
            if fraccion_infectada > umbral_inmunidad:
                print("     - SE ALCANZO INMUNIDAD DE REBAÑO: La epidemia se detuvo naturalmente")
            else:
                print("     - NO SE ALCANZO INMUNIDAD DE REBAÑO: La epidemia podria continuar")
    
    def visualizar_simulacion(self, titulo=None):
        """
        Crea visualizaciones completas de los resultados de la simulacion
        
        EXPLICACION:
        ------------
        Esta funcion genera 4 graficos que muestran diferentes aspectos
        de la dinamica de la epidemia, facilitando la comprension
        de los patrones y tendencias.
        """
        if not self.resultados:
            print("ERROR: No hay resultados para visualizar")
            print("Ejecuta primero la funcion simular()")
            return
        
        # EXTRACCION: Obtener datos de los resultados
        t = self.resultados['tiempo']
        S = self.resultados['S']
        I = self.resultados['I']
        R = self.resultados['R']
        params = self.resultados['parametros']
        metrics = self.resultados['metricas']
        
        # CONFIGURACION: Crear figura con 4 subgraficos
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # GRAFICO 1: Evolucion de los compartimentos
        # EXPLICACION: Muestra como cambian S, I y R con el tiempo
        axes[0, 0].plot(t, S, 'b-', lw=2, label='Susceptibles (S)')
        axes[0, 0].plot(t, I, 'r-', lw=2, label='Infectados (I)')
        axes[0, 0].plot(t, R, 'g-', lw=2, label='Recuperados (R)')
        axes[0, 0].set_xlabel('Dias')
        axes[0, 0].set_ylabel('Numero de personas')
        axes[0, 0].set_title('Evolucion de los Compartimentos SIR')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # MARCADOR: Indicar el pico de la epidemia
        axes[0, 0].axvline(metrics['tiempo_pico'], color='black', linestyle='--', alpha=0.5)
        axes[0, 0].text(metrics['tiempo_pico'], metrics['infectados_pico'] * 0.9,
                       f'Pico: dia {metrics["tiempo_pico"]:.0f}',
                       ha='center', va='bottom', fontsize=9,
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        # GRAFICO 2: Numero reproductivo efectivo (Rt)
        # EXPLICACION: Muestra como cambia la capacidad de transmision
        R_efectivo = params['R0_basico'] * (S / params['poblacion_total'])
        axes[0, 1].plot(t, R_efectivo, 'purple', lw=2)
        axes[0, 1].axhline(y=1, color='red', linestyle='--', alpha=0.7, label='R=1 (umbral)')
        axes[0, 1].axhline(y=params['R0_basico'], color='orange', linestyle=':', 
                          alpha=0.7, label=f'R0={params["R0_basico"]:.2f}')
        axes[0, 1].set_xlabel('Dias')
        axes[0, 1].set_ylabel('R efectivo')
        axes[0, 1].set_title('Numero Reproductivo Efectivo (Rt)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # GRAFICO 3: Nuevos casos diarios
        # EXPLICACION: Muestra la incidencia diaria de la enfermedad
        nuevos_casos = np.gradient(I, t) + params['gamma'] * I
        axes[1, 0].plot(t, nuevos_casos, 'darkred', lw=2)
        axes[1, 0].fill_between(t, 0, nuevos_casos, alpha=0.3, color='darkred')
        axes[1, 0].set_xlabel('Dias')
        axes[1, 0].set_ylabel('Nuevos casos por dia')
        axes[1, 0].set_title('Incidencia Diaria (Nuevos Casos)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # GRAFICO 4: Diagrama de fase S-I
        # EXPLICACION: Muestra la relacion entre susceptibles e infectados
        axes[1, 1].plot(S/params['poblacion_total'], I/params['poblacion_total'], 'b-', lw=2)
        axes[1, 1].scatter(S[0]/params['poblacion_total'], I[0]/params['poblacion_total'], 
                          color='green', s=100, zorder=5, label='Inicio')
        axes[1, 1].scatter(S[-1]/params['poblacion_total'], I[-1]/params['poblacion_total'], 
                          color='red', s=100, zorder=5, label='Final')
        axes[1, 1].set_xlabel('Fraccion Susceptible (S/N)')
        axes[1, 1].set_ylabel('Fraccion Infectada (I/N)')
        axes[1, 1].set_title('Diagrama de Fase S-I')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        # TITULO: Titulo general de la figura
        if titulo is None:
            titulo = f'Modelo SIR: {self.nombre} (R0={params["R0_basico"]:.2f})'
        plt.suptitle(titulo, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        print("\nVISUALIZACIONES GENERADAS:")
        print("-" * 30)
        print("1. Evolucion de compartimentos: Muestra S, I, R en el tiempo")
        print("2. R efectivo: Muestra capacidad de propagacion cambiante")
        print("3. Nuevos casos diarios: Incidencia y acumulados")
        print("4. Diagrama de fase: Relacion S-I sin dimension temporal")
    
    def analizar_sensibilidad(self, parametro, valores, S0, I0, R0, dias, N):
        """
        Analiza como cambian los resultados al variar un parametro
        
        EXPLICACION:
        ------------
        Esta funcion permite entender la sensibilidad del modelo
        a cambios en los parametros beta o gamma.
        Es crucial para evaluar la incertidumbre en las predicciones.
        
        Parametros:
        -----------
        parametro : str
            'beta' o 'gamma' - parametro a variar
        valores : list
            Valores del parametro a probar
        S0, I0, R0 : float
            Condiciones iniciales
        dias : int
            Dias a simular
        N : float
            Poblacion total
        """
        print(f"\nANALISIS DE SENSIBILIDAD: {parametro.upper()}")
        print("=" * 60)
        print("OBJETIVO: Entender como cambios en", parametro, "afectan la epidemia")
        print("-" * 60)
        
        # CONFIGURACION: Crear figura para comparacion
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # COLORES: Asignar colores diferentes a cada valor
        colores = plt.cm.viridis(np.linspace(0, 1, len(valores)))
        
        # ALMACENAMIENTO: Guardar resultados de todas las simulaciones
        resultados_sensibilidad = []
        
        print(f"Probando {len(valores)} valores de {parametro}:")
        for i, valor in enumerate(valores):
            # CONFIGURACION: Establecer parametros segun cual variamos
            if parametro == 'beta':
                beta = valor
                gamma = 1/7  # Valor fijo: 7 dias de infeccion (tipico)
                R0_calculado = beta / gamma
                nombre = f"β={valor:.3f}, R0={R0_calculado:.2f}"
            else:  # gamma
                beta = 0.3  # Valor fijo de transmision
                gamma = valor
                R0_calculado = beta / gamma
                nombre = f"γ={valor:.3f}, R0={R0_calculado:.2f}"
            
            print(f"  • {nombre}")
            
            # SIMULACION: Ejecutar modelo con estos parametros
            self.simular(S0, I0, R0, beta, gamma, dias, N)
            
            # EXTRACCION: Obtener resultados clave
            t = self.resultados['tiempo']
            I = self.resultados['I']
            pico = self.resultados['metricas']['infectados_pico']
            total = self.resultados['metricas']['total_infectados']
            
            # ALMACENAMIENTO: Guardar para analisis posterior
            resultados_sensibilidad.append({
                'valor_parametro': valor,
                'nombre': nombre,
                'color': colores[i],
                'infectados': I,
                'pico': pico,
                'total_infectados': total,
                'R0': R0_calculado,
                'tiempo_pico': self.resultados['metricas']['tiempo_pico']
            })
        
        # GRAFICO 1: Curvas de infectados para todos los valores
        # EXPLICACION: Muestra como cambia la forma de la curva epidemia
        for res in resultados_sensibilidad:
            axes[0].plot(t, res['infectados'], color=res['color'], 
                        lw=2, label=res['nombre'])
        
        axes[0].set_xlabel('Dias')
        axes[0].set_ylabel('Numero de infectados')
        axes[0].set_title(f'Curvas de Infectados - Variando {parametro.upper()}')
        axes[0].legend(fontsize=9, loc='upper right')
        axes[0].grid(True, alpha=0.3)
        
        # GRAFICO 2: Metricas clave vs valor del parametro
        # EXPLICACION: Muestra relaciones cuantitativas
        valores_param = [res['valor_parametro'] for res in resultados_sensibilidad]
        picos = [res['pico'] for res in resultados_sensibilidad]
        totales = [res['total_infectados'] for res in resultados_sensibilidad]
        tiempos_pico = [res['tiempo_pico'] for res in resultados_sensibilidad]
        
        # Subgrafico 2a: Pico de infectados
        ax2a = axes[1]
        ax2a.plot(valores_param, picos, 'o-', color='red', lw=2, markersize=8)
        ax2a.set_xlabel(f'Valor de {parametro}')
        ax2a.set_ylabel('Pico de infectados', color='red')
        ax2a.tick_params(axis='y', labelcolor='red')
        ax2a.grid(True, alpha=0.3)
        
        # Subgrafico 2b: Total infectados (eje secundario)
        ax2b = ax2a.twinx()
        ax2b.plot(valores_param, totales, 's-', color='blue', lw=2, markersize=8)
        ax2b.set_ylabel('Total infectados', color='blue')
        ax2b.tick_params(axis='y', labelcolor='blue')
        
        axes[1].set_title(f'Metricas vs {parametro.upper()}')
        
        # ANOTACIONES: Explicar tendencias
        print("\nCONCLUSIONES DEL ANALISIS DE SENSIBILIDAD:")
        print("-" * 40)
        
        if parametro == 'beta':
            print("• A mayor beta (mas transmision):")
            print("  - Pico mas alto y mas temprano")
            print("  - Mas personas infectadas en total")
            print("  - Epidemia mas rapida y severa")
        else:  # gamma
            print("• A mayor gamma (recuperacion mas rapida):")
            print("  - Pico mas bajo pero mas temprano")
            print("  - Menos personas infectadas en total")
            print("  - Epidemia mas corta pero puede ser mas intensa")
        
        plt.tight_layout()
        plt.show()
        
        return resultados_sensibilidad

# EJEMPLO COMPLETO DE USO DEL MODELO SIR
print("\n" + "="*70)
print("EJEMPLO PRACTICO: SIMULACION DE UNA EPIDEMIA TIPICA")
print("="*70)

# CREACION: Instanciar el modelo
modelo = ModeloSIR("Influenza estacional")

# PARAMETROS: Valores tipicos para influenza
print("\nCONFIGURACION INICIAL:")
print("-" * 40)
print("Enfermedad: Influenza estacional")
print("Poblacion: 10,000 personas")
print("Condiciones iniciales: 9,990 susceptibles, 10 infectados")
print("Parametros: beta=0.3, gamma=1/7 (R0=2.1)")
print("Duracion de simulacion: 100 dias")

# SIMULACION: Ejecutar modelo base
resultados = modelo.simular(
    S0=9990,    # 9,990 susceptibles
    I0=10,      # 10 infectados iniciales
    R0=0,       # 0 recuperados iniciales
    beta=0.3,   # tasa de transmision
    gamma=1/7,  # tasa de recuperacion (7 dias infeccioso)
    dias=100,   # 100 dias de simulacion
    N=10000     # poblacion total
)

# VISUALIZACION: Ver resultados graficos
modelo.visualizar_simulacion()

# EJERCICIO PRACTICO PARA EL ESTUDIANTE
print("\n" + "="*70)
print("EJERCICIO PRACTICO: MODELANDO COVID-19")
print("="*70)

print("\nINSTRUCCIONES:")
print("-" * 40)
print("1. Crea una nueva instancia del modelo para COVID-19")
print("2. Investiga parametros tipicos para COVID-19:")
print("   - R0 basico: 2.5-3.0")
print("   - Duracion infecciosa: 10-14 dias")
print("3. Simula una epidemia en una ciudad de 1,000,000 habitantes")
print("4. Analiza el efecto del distanciamiento social (reducir beta 40%)")
print("5. Evalua el impacto de la vacunacion (50% de la poblacion)")

print("\nCODIGO DE EJEMPLO PARA COMENZAR:")
print("-" * 40)
print("""
# 1. Crear modelo para COVID-19
modelo_covid = ModeloSIR("COVID-19")

# 2. Estimar parametros (ejemplo)
# R0 = 2.8, duracion infecciosa = 12 dias
# gamma = 1/12 = 0.0833
# beta = R0 * gamma = 2.8 * 0.0833 = 0.233

# 3. Simular epidemia base
resultados_covid = modelo_covid.simular(
    S0=999000,      # 999,000 susceptibles
    I0=1000,        # 1,000 infectados iniciales
    R0=0,           # 0 recuperados
    beta=0.233,     # tasa transmision calculada
    gamma=1/12,     # 12 dias infeccioso
    dias=200,       # 200 dias
    N=1000000       # 1 millon habitantes
)

# 4. Visualizar resultados
modelo_covid.visualizar_simulacion()

# 5. Analizar intervenciones
# (Completa este ejercicio)
""")

print("\nPREGUNTAS PARA REFLEXION:")
print("-" * 40)
print("1. ¿Que sucede si R0 es menor que 1?")
print("2. ¿Por que el pico de la epidemia ocurre antes con mayor transmision?")
print("3. ¿Cual intervencion es mas efectiva: reducir transmision o aumentar recuperacion?")
print("4. ¿Como afecta la vacunacion al umbral de inmunidad de rebaño?")
print("5. ¿Que limitaciones tiene el modelo SIR para enfermedades reales?")

print("\n" + "="*70)
print("RESUMEN DEL MODULO 5: MODELOS SIR")
print("="*70)
print("\nCONCEPTOS CLAVE APRENDIDOS:")
print("-" * 40)
print("1. Ecuaciones diferenciales del modelo SIR")
print("2. Calculo de R0 y R efectivo")
print("3. Simulacion de epidemias con Python")
print("4. Analisis de sensibilidad a parametros")
print("5. Interpretacion epidemiologica de resultados")

print("\nHERRAMIENTAS DESARROLLADAS:")
print("-" * 40)
print("• Clase ModeloSIR completa con todas las funcionalidades")
print("• Visualizaciones profesionales para comunicacion cientifica")
print("• Metodos para analisis de sensibilidad")
print("• Ejemplos practicos con enfermedades reales")

print("\nAPLICACIONES EN EPIDEMIOLOGIA:")
print("-" * 40)
print("• Prediccion de curvas epidemicas")
print("• Evaluacion de estrategias de control")
print("• Calculo de umbrales de inmunidad de rebaño")
print("• Planificacion de recursos sanitarios")
print("• Comunicacion de riesgos a la poblacion")

# EJERCICIOS ADICIONALES
print("\n" + "="*70)
print("EJERCICIOS ADICIONALES PARA PROFUNDIZAR")
print("="*70)

print("\nEJERCICIO 1: Modelando una Enfermedad con Superpropagacion")
print("-" * 50)
print("""
OBJETIVO: Modificar el modelo SIR para incluir heterogeneidad
en la transmision, donde algunos individuos (superpropagadores)
tienen mayor capacidad de contagio.

INSTRUCCIONES:
1. Crear una subclase de ModeloSIR
2. Modificar las ecuaciones para incluir dos tipos de infectados:
   - Infectados normales (transmision beta_normal)
   - Superpropagadores (transmision beta_alto)
3. Simular diferentes proporciones de superpropagadores
4. Analizar como afecta a la dinamica de la epidemia

PARAMETROS SUGERIDOS:
- Poblacion: 10,000
- 1% de superpropagadores inicialmente
- beta_normal = 0.2
- beta_super = 1.0 (5 veces mas transmisivo)
- gamma = 1/7
""")

print("\nEJERCICIO 2: Modelo SIR con Natalidad y Mortalidad")
print("-" * 50)
print("""
OBJETIVO: Incluir nacimientos (aumentan susceptibles)
y muertes (en todos los compartimentos) para modelar
enfermedades endemicas.

MODIFICACIONES A LAS ECUACIONES:
dS/dt = μ*N - β*S*I/N - μ*S
dI/dt = β*S*I/N - γ*I - μ*I
dR/dt = γ*I - μ*R

Donde μ es la tasa de mortalidad (y natalidad, asumiendo
poblacion constante).

INSTRUCCIONES:
1. Crear una subclase ModeloSIRDemografico
2. Agregar parametro mu (tasa de mortalidad/natalidad)
3. Modificar las ecuaciones diferenciales
4. Simular una enfermedad endemica por 10 anos
5. Analizar el equilibrio endemico
""")

print("\nEJERCICIO 3: Validacion con Datos Reales")
print("-" * 50)
print("""
OBJETIVOS:
1. Descargar datos reales de una epidemia (ej: COVID-19)
2. Implementar ajuste de parametros por minimos cuadrados
3. Validar la capacidad predictiva del modelo
4. Calcular intervalos de confianza para las predicciones

PASOS:
1. Cargar datos de casos diarios desde una fuente confiable
2. Definir funcion de error entre modelo y datos reales
3. Usar optimizacion (scipy.optimize) para encontrar
   beta y gamma que minimicen el error
4. Validar con datos fuera de muestra
5. Calcular incertidumbre en las predicciones

HERRAMIENTAS:
- pandas para manejo de datos
- scipy.optimize para ajuste de parametros
- matplotlib para visualizacion
""")

print("\n" + "="*70)
print("RECURSOS Y REFERENCIAS")
print("="*70)

print("\nBIBLIOGRAFIA RECOMENDADA:")
print("-" * 30)
print("1. 'Mathematical Models in Epidemiology' por Fred Brauer")
print("2. 'Infectious Diseases of Humans' por Roy M. Anderson y Robert M. May")
print("3. 'Modeling Infectious Diseases in Humans and Animals' por Matt J. Keeling")

print("\nARTICULOS CIENTIFICOS FUNDAMENTALES:")
print("-" * 30)
print("• Kermack, W. O., & McKendrick, A. G. (1927).")
print("  'A contribution to the mathematical theory of epidemics'")
print("• Hethcote, H. W. (2000). 'The mathematics of infectious diseases'")

print("\nRECURSOS EN LINEA:")
print("-" * 30)
print("• COVID-19 Data Repository by Johns Hopkins University")
print("• Our World in Data: Epidemics and Pandemics")
print("• R Epidemics Consortium (RECON)")

print("\nSOFTWARE Y LIBRERIAS:")
print("-" * 30)
print("• Epidemiological modeling: epipy (Python), EpiModel (R)")
print("• Visualizacion: plotly, bokeh, dash")
print("• Analisis de datos: pandas, numpy, scipy")

print("\nPRACTICAS RECOMENDADAS:")
print("-" * 30)
print("1. Documentacion: Comentar siempre el codigo, especialmente formulas")
print("2. Validacion: Comparar con soluciones analiticas cuando sea posible")
print("3. Unidades: Mantener consistencia en unidades (dias, personas, etc.)")
print("4. Reproducibilidad: Usar sem
            titulo = f'Modelo SIR: {self.nombre} (R0={params["R0_basico"]:.2f})'
        plt.suptitle(titulo, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    def analizar_sensibilidad(self, parametro, valores, S0, I0, R0, dias, N):
        """
        Analiza la sensibilidad del modelo a cambios en un parametro
        
        EXPLICACION:
        ------------
        Esta funcion permite estudiar como cambian los resultados
        cuando variamos un parametro especifico, lo cual es util
        para entender la incertidumbre en las predicciones.
        
        Parametros:
        -----------
        parametro : str
            'beta' o 'gamma' - parametro a variar
        valores : list
            Lista de valores a probar para el parametro
        S0, I0, R0 : float
            Condiciones iniciales
        dias : int
            Dias a simular
        N : float
            Poblacion total
        """
        print(f"\nANALISIS DE SENSIBILIDAD: {parametro.upper()}")
        print("-" * 50)
        
        # CONFIGURACION: Crear figura para los graficos
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # CONFIGURACION: Colores para diferentes valores
        colores = plt.cm.viridis(np.linspace(0, 1, len(valores)))
        
        # ALMACENAMIENTO: Resultados de todas las simulaciones
        resultados_sensibilidad = []
        
        # SIMULACION: Ejecutar simulaciones para cada valor
        for i, valor in enumerate(valores):
            # CONFIGURACION: Establecer parametros segun el parametro a variar
            if parametro == 'beta':
                beta = valor
                gamma = 1/7  # Valor fijo: 7 dias de infeccion
            else:  # gamma
                beta = 0.3  # Valor fijo
                gamma = valor
            
            # ETIQUETA: Crear nombre descriptivo para la simulacion
            if parametro == 'beta':
                nombre = f"beta={valor:.3f}, R0={valor/gamma:.2f}"
            else:
                nombre = f"gamma={valor:.3f}, R0={beta/valor:.2f}"
            
            print(f"  * {nombre}")
            
            # SIMULACION: Ejecutar simulacion con estos parametros
            self.simular(S0, I0, R0, beta, gamma, dias, N)
            
            # EXTRACCION: Obtener datos relevantes
            t = self.resultados['tiempo']
            I = self.resultados['I']
            pico = self.resultados['metricas']['infectados_pico']
            total = self.resultados['metricas']['total_infectados']
            
            # ALMACENAMIENTO: Guardar resultados para analisis posterior
            resultados_sensibilidad.append({
                'valor_parametro': valor,
                'nombre': nombre,
                'color': colores[i],
                'infectados': I,
                'pico': pico,
                'total_infectados': total,
                'R0': beta/gamma
            })
        
        # GRAFICO 1: Curvas de infectados para todos los valores
        for res in resultados_sensibilidad:
            axes[0].plot(t, res['infectados'], color=res['color'], 
                        lw=2, label=res['nombre'])
        
        axes[0].set_xlabel('Dias')
        axes[0].set_ylabel('Numero de infectados')
        axes[0].set_title(f'Curvas de Infectados - Variando {parametro.upper()}')
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.3)
        
        # GRAFICO 2: Metricas vs valor del parametro
        valores_param = [res['valor_parametro'] for res in resultados_sensibilidad]
        picos = [res['pico'] for res in resultados_sensibilidad]
        totales = [res['total_infectados'] for res in resultados_sensibilidad]
        
        axes[1].plot(valores_param, picos, 'o-', color='red', lw=2, label='Pico de infectados')
        axes[1].plot(valores_param, totales, 's-', color='blue', lw=2, label='Total infectados')
        axes[1].set_xlabel(f'Valor de {parametro}')
        axes[1].set_ylabel('Numero de personas')
        axes[1].set_title(f'Metricas vs {parametro.upper()}')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # VISUALIZACION: Mostrar graficos
        plt.tight_layout()
        plt.show()
        
        return resultados_sensibilidad

# EJEMPLO PRINCIPAL: Uso del modelo SIR
print("\nEJEMPLO: MODELO SIR PARA UNA ENFERMEDAD INFECCIOSA")
print("=" * 70)

# CREACION: Instanciar el modelo
modelo_sir = ModeloSIR("Influenza estacional")

# SIMULACION: Ejecutar simulacion con parametros tipicos
resultados = modelo_sir.simular(
    S0=9990,      # 9990 susceptibles iniciales
    I0=10,        # 10 infectados iniciales
    R0=0,         # 0 recuperados iniciales
    beta=0.3,     # tasa de transmision
    gamma=0.1,    # tasa de recuperacion (1/10 = 10 dias infecciosos)
    dias=200,     # 200 dias de simulacion
    N=10000       # poblacion total
)

# VISUALIZACION: Mostrar resultados graficos
modelo_sir.visualizar_simulacion()

# ANALISIS: Sensibilidad a beta (tasa de transmision)
print("\nANALISIS DE SENSIBILIDAD A BETA (TASA DE TRANSMISION)")
print("=" * 70)

valores_beta = [0.1, 0.2, 0.3, 0.4, 0.5]
sensibilidad_beta = modelo_sir.analizar_sensibilidad(
    parametro='beta',
    valores=valores_beta,
    S0=9990,
    I0=10,
    R0=0,
    dias=200,
    N=10000
)

# ANALISIS: Sensibilidad a gamma (tasa de recuperacion)
print("\nANALISIS DE SENSIBILIDAD A GAMMA (TASA DE RECUPERACION)")
print("=" * 70)

valores_gamma = [0.05, 0.1, 0.15, 0.2, 0.25]  # Duraciones: 20, 10, 6.7, 5, 4 dias
sensibilidad_gamma = modelo_sir.analizar_sensibilidad(
    parametro='gamma',
    valores=valores_gamma,
    S0=9990,
    I0=10,
    R0=0,
    dias=200,
    N=10000
)

# EJERCICIO PRACTICO: Estimacion de R0 a partir de datos observados
print("\nEJERCICIO PRACTICO: ESTIMACION DE R0 A PARTIR DE DATOS")
print("=" * 70)

def estimar_r0_datos_observados(casos_iniciales, tasa_crecimiento, duracion_infeccion):
    """
    Estima R0 a partir de datos observados en la fase inicial
    
    EXPLICACION:
    ------------
    En la fase inicial de una epidemia, cuando casi toda la poblacion
    es susceptible, el crecimiento es aproximadamente exponencial.
    Podemos usar esta propiedad para estimar R0.
    
    Formula:
    --------
    R0 = 1 + tasa_crecimiento * duracion_infeccion
    
    Parametros:
    -----------
    casos_iniciales : array
        Casos observados en los primeros dias
    tasa_crecimiento : float
        Tasa de crecimiento exponencial inicial
    duracion_infeccion : float
        Duracion promedio de la infeccion (dias)
    
    Retorna:
    --------
    dict : Diccionario con los parametros estimados
    """
    # CALCULO: Gamma (tasa de recuperacion)
    gamma = 1 / duracion_infeccion
    
    # ESTIMACION: Beta usando crecimiento exponencial inicial
    # En fase inicial: dI/dt ≈ (beta - gamma) * I
    # Entonces: tasa_crecimiento = beta - gamma
    beta = tasa_crecimiento + gamma
    
    # CALCULO: R0 estimado
    R0_estimado = beta / gamma
    
    return {
        'beta_estimado': beta,
        'gamma_estimado': gamma,
        'R0_estimado': R0_estimado,
        'tasa_crecimiento': tasa_crecimiento,
        'duracion_infeccion': duracion_infeccion
    }

# EJEMPLO: Estimacion con datos simulados
print("Estimando R0 para una enfermedad con:")
print("  * Tasa de crecimiento inicial: 0.2 (20% diario)")
print("  * Duracion de infeccion: 7 dias")

resultados_estimacion = estimar_r0_datos_observados(
    casos_iniciales=[10, 12, 14, 17, 20],  # Ejemplo de crecimiento
    tasa_crecimiento=0.2,
    duracion_infeccion=7
)

print(f"\nRESULTADOS DE LA ESTIMACION:")
print(f"  * Beta estimado: {resultados_estimacion['beta_estimado']:.3f}")
print(f"  * Gamma estimado: {resultados_estimacion['gamma_estimado']:.3f}")
print(f"  * R0 estimado: {resultados_estimacion['R0_estimado']:.2f}")

# INTERPRETACION: Analisis del R0 estimado
R0_estimado = resultados_estimacion['R0_estimado']
if R0_estimado < 1:
    print("  * INTERPRETACION: Enfermedad en declive (R0 < 1)")
elif R0_estimado < 1.5:
    print("  * INTERPRETACION: Propagacion lenta")
elif R0_estimado < 3:
    print("  * INTERPRETACION: Propagacion moderada")
else:
    print("  * INTERPRETACION: Propagacion rapida")

# EJERCICIO AVANZADO: Modelo SIR con intervenciones
print("\nEJERCICIO AVANZADO: MODELO SIR CON INTERVENCIONES")
print("=" * 70)

class ModeloSIRConIntervenciones(ModeloSIR):
    """
    Extension del modelo SIR que incluye intervenciones de salud publica
    
    EXPLICACION:
    ------------
    Esta clase extiende el modelo SIR basico para incorporar
    intervenciones como distanciamiento social, vacunacion
    y aislamiento de casos.
    
    Intervenciones implementadas:
    1. Distanciamiento social (reduce beta)
    2. Vacunacion (mueve personas de S a R)
    3. Aislamiento de casos (reduce contacto efectivo)
    """
    
    def __init__(self, nombre_enfermedad="Enfermedad con intervenciones"):
        super().__init__(nombre_enfermedad)
        self.intervenciones = []
        
    def agregar_intervencion(self, tipo, dia_inicio, dia_fin, parametro, valor):
        """
        Agrega una intervencion al modelo
        
        Parametros:
        -----------
        tipo : str
            'distanciamiento', 'vacunacion', 'aislamiento'
        dia_inicio : int
            Dia en que comienza la intervencion
        dia_fin : int
            Dia en que termina la intervencion
        parametro : str
            Parametro afectado ('beta', 'S', 'I', etc.)
        valor : float
            Valor del parametro durante la intervencion
        """
        intervencion = {
            'tipo': tipo,
            'dia_inicio': dia_inicio,
            'dia_fin': dia_fin,
            'parametro': parametro,
            'valor': valor
        }
        self.intervenciones.append(intervencion)
        print(f"Intervencion agregada: {tipo} (dias {dia_inicio}-{dia_fin})")
    
    def simular_con_intervenciones(self, S0, I0, R0, beta_base, gamma, dias, N):
        """
        Simula epidemia con intervenciones usando metodo de Euler
        
        EXPLICACION:
        ------------
        Esta funcion implementa una simulacion paso a paso que permite
        cambiar parametros dinamicamente durante la simulacion,
        representando intervenciones que comienzan y terminan
        en momentos especificos.
        
        Parametros:
        -----------
        S0, I0, R0 : float
            Condiciones iniciales
        beta_base : float
            Tasa de transmision base (sin intervenciones)
        gamma : float
            Tasa de recuperacion
        dias : int
            Dias a simular
        N : float
            Poblacion total
        """
        print(f"\nSIMULACION CON INTERVENCIONES: {self.nombre}")
        print(f"Numero de intervenciones: {len(self.intervenciones)}")
        print("-" * 60)
        
        # CONFIGURACION: Paso de tiempo mas fino para mayor precision
        t = np.arange(0, dias, 0.1)  # Paso de 0.1 dias
        S = np.zeros_like(t)
        I = np.zeros_like(t)
        R = np.zeros_like(t)
        
        # INICIALIZACION: Condiciones iniciales
        S[0] = S0
        I[0] = I0
        R[0] = R0
        
        # SIMULACION: Metodo de Euler paso a paso
        for i in range(1, len(t)):
            # DETERMINACION: Beta actual considerando intervenciones
            beta_actual = beta_base
            
            # APLICACION: Intervenciones activas en este tiempo
            for interv in self.intervenciones:
                if interv['dia_inicio'] <= t[i] <= interv['dia_fin']:
                    if interv['parametro'] == 'beta':
                        beta_actual = interv['valor']
                    elif interv['parametro'] == 'S' and interv['tipo'] == 'vacunacion':
                        # Vacunacion: mover personas de S a R
                        tasa_vacunacion = interv['valor']
                        vacunados = S[i-1] * tasa_vacunacion * 0.1  # 0.1 es el paso de tiempo
                        S[i-1] -= vacunados
                        R[i-1] += vacunados
            
            # CALCULO: Ecuaciones diferenciales
            dSdt = -beta_actual * S[i-1] * I[i-1] / N
            dIdt = beta_actual * S[i-1] * I[i-1] / N - gamma * I[i-1]
            dRdt = gamma * I[i-1]
            
            # ACTUALIZACION: Estados
            S[i] = S[i-1] + dSdt * 0.1
            I[i] = I[i-1] + dIdt * 0.1
            R[i] = R[i-1] + dRdt * 0.1
            
            # VALIDACION: Asegurar no negatividad
            S[i] = max(0, S[i])
            I[i] = max(0, I[i])
            R[i] = max(0, R[i])
        
        # ALMACENAMIENTO: Resultados
        self.resultados = {
            'tiempo': t,
            'S': S,
            'I': I,
            'R': R,
            'parametros': {
                'beta_base': beta_base,
                'gamma': gamma,
                'R0_basico': beta_base / gamma,
                'poblacion_total': N
            },
            'intervenciones': self.intervenciones
        }
        
        # CALCULO: Metricas clave
        idx_pico = np.argmax(I)
        self.resultados['metricas'] = {
            'tiempo_pico': t[idx_pico],
            'infectados_pico': I[idx_pico],
            'total_infectados': I[-1] + R[-1],
            'fraccion_infectada': (I[-1] + R[-1]) / N
        }
        
        # ANALISIS: Impacto de las intervenciones
        self._mostrar_impacto_intervenciones()
        
        return self.resultados
    
    def _mostrar_impacto_intervenciones(self):
        """Muestra el impacto de las intervenciones comparando con el escenario base"""
        if not self.intervenciones:
            print("No hay intervenciones para mostrar")
            return
        
        print("\nIMPACTO DE LAS INTERVENCIONES:")
        print("-" * 40)
        
        # COMPARACION: Simular sin intervenciones
        modelo_sin = ModeloSIR(f"{self.nombre} (sin intervenciones)")
        resultados_sin = modelo_sin.simular(
            S0=self.resultados['S'][0],
            I0=self.resultados['I'][0],
            R0=self.resultados['R'][0],
            beta=self.resultados['parametros']['beta_base'],
            gamma=self.resultados['parametros']['gamma'],
            dias=int(self.resultados['tiempo'][-1]),
            N=self.resultados['parametros']['poblacion_total']
        )
        
        # CALCULO: Comparacion de metricas
        pico_con = self.resultados['metricas']['infectados_pico']
        pico_sin = resultados_sin['metricas']['infectados_pico']
        total_con = self.resultados['metricas']['total_infectados']
        total_sin = resultados_sin['metricas']['total_infectados']
        
        reduccion_pico = (pico_sin - pico_con) / pico_sin * 100
        reduccion_total = (total_sin - total_con) / total_sin * 100
        
        print(f"  * Pico de infectados:")
        print(f"    - Sin intervenciones: {pico_sin:,.0f}")
        print(f"    - Con intervenciones: {pico_con:,.0f}")
        print(f"    - Reduccion: {reduccion_pico:.1f}%")
        
        print(f"\n  * Total de infectados:")
        print(f"    - Sin intervenciones: {total_sin:,.0f}")
        print(f"    - Con intervenciones: {total_con:,.0f}")
        print(f"    - Reduccion: {reduccion_total:.1f}%")
        
        # VISUALIZACION: Comparacion grafica
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # GRAFICO 1: Comparacion de infectados
        axes[0].plot(self.resultados['tiempo'], self.resultados['I'], 
                    'r-', lw=2, label='Con intervenciones')
        axes[0].plot(resultados_sin['tiempo'], resultados_sin['I'], 
                    'r--', lw=2, alpha=0.7, label='Sin intervenciones')
        axes[0].set_xlabel('Dias')
        axes[0].set_ylabel('Infectados')
        axes[0].set_title('Comparacion: Con vs Sin Intervenciones')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # MARCADORES: Periodos de intervencion
        for interv in self.intervenciones:
            axes[0].axvspan(interv['dia_inicio'], interv['dia_fin'], 
                          alpha=0.2, color='gray', label='Intervencion' if 'Intervencion' not in axes[0].get_legend_handles_labels()[1] else "")
        
        # GRAFICO 2: Beta a lo largo del tiempo
        beta_tiempo = np.ones_like(self.resultados['tiempo']) * self.resultados['parametros']['beta_base']
        
        for interv in self.intervenciones:
            if interv['parametro'] == 'beta':
                mask = (self.resultados['tiempo'] >= interv['dia_inicio']) & (self.resultados['tiempo'] <= interv['dia_fin'])
                beta_tiempo[mask] = interv['valor']
        
        axes[1].plot(self.resultados['tiempo'], beta_tiempo, 'purple', lw=2)
        axes[1].set_xlabel('Dias')
        axes[1].set_ylabel('Beta (tasa transmision)')
        axes[1].set_title('Tasa de Transmision con Intervenciones')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

# EJEMPLO: Uso del modelo con intervenciones
print("\nEJEMPLO: MODELO SIR CON DISTANCIAMIENTO SOCIAL")
print("=" * 70)

# CREACION: Modelo con intervenciones
modelo_intervenciones = ModeloSIRConIntervenciones("Influenza con distanciamiento")

# CONFIGURACION: Agregar intervenciones
modelo_intervenciones.agregar_intervencion(
    tipo='distanciamiento',
    dia_inicio=30,
    dia_fin=90,
    parametro='beta',
    valor=0.15  # Reduccion del 50% en transmision
)

modelo_intervenciones.agregar_intervencion(
    tipo='vacunacion',
    dia_inicio=60,
    dia_fin=120,
    parametro='S',
    valor=0.01  # 1% de susceptibles vacunados por dia
)

# SIMULACION: Ejecutar simulacion con intervenciones
resultados_intervenciones = modelo_intervenciones.simular_con_intervenciones(
    S0=9990,
    I0=10,
    R0=0,
    beta_base=0.3,
    gamma=0.1,
    dias=200,
    N=10000
)

# RESUMEN FINAL DEL MODULO
print("\n" + "=" * 70)
print("RESUMEN DEL MODULO 5: MODELOS SIR")
print("=" * 70)
print("\nCONCEPTOS CLAVE APRENDIDOS:")
print("1. Ecuaciones diferenciales del modelo SIR")
print("2. Numero reproductivo basico (R0) y efectivo (Rt)")
print("3. Inmunidad de rebaño y su calculo")
print("4. Analisis de sensibilidad de parametros")
print("5. Modelado de intervenciones de salud publica")
print("\nHABILIDADES DESARROLLADAS:")
print("1. Implementacion del modelo SIR en Python")
print("2. Simulacion numerica de epidemias")
print("3. Visualizacion de resultados epidemiologicos")
print("4. Estimacion de parametros a partir de datos")
print("5. Analisis de impacto de intervenciones")
print("\nAPLICACIONES PRACTICAS:")
print("1. Prediccion de curvas epidemicas")
print("2. Evaluacion de estrategias de control")
print("3. Planificacion de recursos sanitarios")
print("4. Comunicacion de riesgos a la poblacion")
print("\nEJERCICIOS RECOMENDADOS:")
print("1. Modificar parametros y observar efectos")
print("2. Simular diferentes escenarios de intervencion")
print("3. Estimar R0 para datos reales de brotes")
print("4. Comparar modelos SIR con datos observados")
print("\nRECURSOS ADICIONALES:")
print("1. Libro: 'Mathematical Models in Epidemiology'")
print("2. Software: EpiModel (R), Epipy (Python)")
print("3. Datos: Our World in Data, Johns Hopkins")
print("4. Tutoriales: Coursera - Epidemics Models")

print("\n" + "=" * 70)
print("MODULO 5 COMPLETADO EXITOSAMENTE")
print("=" * 70)
