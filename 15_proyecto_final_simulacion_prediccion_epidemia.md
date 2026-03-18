# Modulo 15: Proyecto Final - Simulacion y Prediccion de una Epidemia

## Objetivo del Modulo
Integrar todos los conocimientos adquiridos en los modulos anteriores para desarrollar un sistema completo de simulacion y prediccion de una epidemia, incluyendo modelado, analisis de datos, implementacion de IA, evaluacion de intervenciones y comunicacion de resultados para la toma de decisiones en salud publica.

---

## 15.1 Descripcion del Proyecto Final

### Contexto Epidemiologico: Simulacion de un Brote de Enfermedad Respiratoria

**Escenario:** Una enfermedad respiratoria emergente (ERE-2026) se detecta en una ciudad de 1,000,000 de habitantes. Como epidemiologo computacional, debes:

1. **Modelar** la propagacion de la enfermedad
2. **Predecir** la evolucion del brote
3. **Evaluar** intervenciones de control
4. **Recomendar** estrategias optimas
5. **Comunicar** resultados a autoridades sanitarias

### Requisitos del Proyecto

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.integrate import odeint
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import tensorflow as tf
from tensorflow import keras
import networkx as nx
import warnings
warnings.filterwarnings('ignore')

print("PROYECTO FINAL: SIMULACION Y PREDICCION DE EPIDEMIA")
print("=" * 70)
print("ENFERMEDAD: ERE-2026 (Enfermedad Respiratoria Emergente)")
print("POBLACION: 1,000,000 habitantes")
print("DURACION: 180 dias de simulacion")
print("=" * 70)

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
```

---

## 15.2 Sistema Integral de Simulacion Epidemiologica

### Clase Principal del Proyecto Final

```python
class SistemaEpidemiologicoCompleto:
    """
    Sistema integral para simulacion y prediccion de epidemias
    
    Integra:
    1. Modelos compartimentales (SIR/SEIR)
    2. Analisis de datos epidemiologicos
    3. Redes de contacto y propagacion
    4. Modelos de machine learning para prediccion
    5. Deep learning para alerta temprana
    6. Evaluacion de intervenciones
    7. Visualizacion y reportes
    """
    
    def __init__(self, nombre_epidemia="ERE-2026", poblacion_total=1000000):
        """
        Inicializa el sistema epidemiologico completo
        
        EXPLICACION:
        ------------
        Este sistema integra multiples componentes para proporcionar
        una vision holistica de una epidemia y herramientas para
        su control y prediccion.
        
        Parametros:
        -----------
        nombre_epidemia : str
            Nombre de la enfermedad a modelar
        poblacion_total : int
            Poblacion total de la ciudad/region
        """
        self.nombre_epidemia = nombre_epidemia
        self.poblacion_total = poblacion_total
        self.datos = {}
        self.modelos = {}
        self.simulaciones = {}
        self.intervenciones = {}
        self.reportes = {}
        
        print(f"\nSISTEMA EPIDEMIOLOGICO COMPLETO INICIALIZADO")
        print(f"Enfermedad: {nombre_epidemia}")
        print(f"Poblacion: {poblacion_total:,} habitantes")
        print("=" * 60)
    
    def fase_1_generacion_datos_realistas(self):
        """
        Fase 1: Generacion de datos epidemiologicos realistas
        
        EXPLICACION:
        ------------
        Genera un dataset completo que simula una epidemia real con:
        - Datos individuales de pacientes
        - Series temporales de casos
        - Variables ambientales y demograficas
        - Red de contactos entre individuos
        
        Estos datos serviran como base para todas las analisis posteriores.
        """
        print("\n" + "="*70)
        print("FASE 1: GENERACION DE DATOS EPIDEMIOLOGICOS REALISTAS")
        print("="*70)
        
        # 1.1 Datos demograficos de la poblacion
        print("\n1.1 GENERANDO DATOS DEMOGRAFICOS...")
        datos_demograficos = self._generar_datos_demograficos()
        self.datos['demograficos'] = datos_demograficos
        
        # 1.2 Red de contactos social
        print("\n1.2 CONSTRUYENDO RED DE CONTACTOS...")
        red_contactos = self._construir_red_contactos(datos_demograficos)
        self.datos['red_contactos'] = red_contactos
        
        # 1.3 Variables ambientales temporales
        print("\n1.3 GENERANDO VARIABLES AMBIENTALES...")
        datos_ambientales = self._generar_datos_ambientales()
        self.datos['ambientales'] = datos_ambientales
        
        # 1.4 Simulacion inicial del brote
        print("\n1.4 SIMULANDO BROTE INICIAL...")
        brote_inicial = self._simular_brote_inicial(datos_demograficos, red_contactos)
        self.datos['brote_inicial'] = brote_inicial
        
        print("\n✅ FASE 1 COMPLETADA: Datos generados exitosamente")
        return self.datos
    
    def _generar_datos_demograficos(self, n_muestras=None):
        """
        Genera datos demograficos realistas para la poblacion
        
        EXPLICACION:
        ------------
        Crea un dataset con variables demograficas clave que afectan
        la susceptibilidad y severidad de enfermedades respiratorias:
        - Edad (distribucion real de poblacion)
        - Comorbilidades (diabetes, hipertension, etc.)
        - Factores de riesgo (tabaquismo, obesidad)
        - Acceso a servicios de salud
        - Nivel socioeconomico
        """
        if n_muestras is None:
            n_muestras = min(10000, self.poblacion_total // 100)  # Muestra representativa
        
        np.random.seed(42)
        
        # Distribucion de edad (piramide poblacional realista)
        # EXPLICACION: Usamos una distribucion con cola hacia adultos mayores
        edades = np.random.gamma(shape=10, scale=4, size=n_muestras).clip(0, 100)
        
        # Generar otras variables demograficas
        datos = {
            'id': range(n_muestras),
            'edad': edades,
            'sexo': np.random.choice(['M', 'F'], n_muestras, p=[0.48, 0.52]),
            'zona_residencia': np.random.choice(['Urbana', 'Suburbana', 'Rural'], n_muestras,
                                               p=[0.7, 0.2, 0.1]),
            'nivel_educativo': np.random.choice(['Basico', 'Medio', 'Superior'], n_muestras,
                                               p=[0.3, 0.5, 0.2]),
            'ingreso_mensual': np.random.lognormal(8.5, 0.8, n_muestras).clip(100, 10000)
        }
        
        # Variables de salud (correlacionadas con edad)
        datos['imc'] = np.random.normal(25, 5, n_muestras).clip(15, 45)
        datos['fumador'] = (np.random.random(n_muestras) < 0.25).astype(int)
        
        # Comorbilidades (probabilidad aumenta con edad)
        prob_diabetes = 1 / (1 + np.exp(-(edades - 50) / 10))
        datos['diabetes'] = (np.random.random(n_muestras) < prob_diabetes).astype(int)
        
        prob_hipertension = 1 / (1 + np.exp(-(edades - 45) / 8))
        datos['hipertension'] = (np.random.random(n_muestras) < prob_hipertension).astype(int)
        
        prob_obesidad = np.where(datos['imc'] > 30, 0.7, 0.1)
        datos['obesidad'] = (np.random.random(n_muestras) < prob_obesidad).astype(int)
        
        # Acceso a servicios de salud (correlacionado con ingreso)
        prob_acceso = 1 / (1 + np.exp(-(datos['ingreso_mensual'] - 2000) / 500))
        datos['acceso_salud'] = (np.random.random(n_muestras) < prob_acceso).astype(int)
        
        # Calcular score de riesgo individual
        datos['score_riesgo'] = self._calcular_score_riesgo(datos)
        
        # Crear DataFrame
        df = pd.DataFrame(datos)
        
        print(f"  • Muestras generadas: {n_muestras}")
        print(f"  • Edad promedio: {df['edad'].mean():.1f} años")
        print(f"  • Comorbilidades: Diabetes {df['diabetes'].mean()*100:.1f}%, "
              f"Hipertension {df['hipertension'].mean()*100:.1f}%")
        print(f"  • Score riesgo promedio: {df['score_riesgo'].mean():.2f}")
        
        return df
    
    def _calcular_score_riesgo(self, datos):
        """
        Calcula un score de riesgo individual para la enfermedad
        
        EXPLICACION:
        ------------
        Combina multiples factores de riesgo en un score numerico
        que predice la probabilidad de infeccion severa.
        
        Factores considerados:
        - Edad (el mayor factor de riesgo)
        - Comorbilidades (diabetes, hipertension, obesidad)
        - Factores de comportamiento (tabaquismo)
        - Acceso a salud (proxy de atencion temprana)
        """
        score = np.zeros(len(datos['edad']))
        
        # Edad (efecto no lineal: mayor riesgo despues de 50)
        score += np.where(datos['edad'] > 50, (datos['edad'] - 50) * 0.1, 0)
        score += np.where(datos['edad'] > 65, 2.0, 0)
        score += np.where(datos['edad'] > 80, 1.0, 0)
        
        # Comorbilidades
        score += datos['diabetes'] * 1.5
        score += datos['hipertension'] * 1.0
        score += datos['obesidad'] * 1.2
        
        # Factores de comportamiento
        score += datos['fumador'] * 0.8
        
        # Acceso a salud (efecto protector)
        score -= datos['acceso_salud'] * 0.5
        
        # Normalizar score
        score = (score - score.min()) / (score.max() - score.min())
        
        return score
    
    def _construir_red_contactos(self, datos_demograficos):
        """
        Construye una red de contactos social realista
        
        EXPLICACION:
        ------------
        Crea un grafo donde:
        - Nodos: Individuos de la poblacion
        - Aristas: Contactos frecuentes entre individuos
        - Peso de aristas: Frecuencia/intensidad del contacto
        
        La red tiene estructura comunitaria que refleja:
        - Familias (grupos muy conectados)
        - Lugares de trabajo/escuela
        - Comunidades geograficas
        - Contactos aleatorios (transporte publico, etc.)
        """
        print("  • Construyendo red de contactos...")
        
        n_personas = len(datos_demograficos)
        G = nx.Graph()
        
        # Agregar nodos con atributos
        for idx, row in datos_demograficos.iterrows():
            G.add_node(idx, **row.to_dict())
        
        # 1. Conexiones familiares (grupos de 2-6 personas)
        print("    - Creando conexiones familiares...")
        familias = []
        personas_restantes = set(range(n_personas))
        
        while len(personas_restantes) > 10:  # Dejar algunas personas sin familia
            tamano = np.random.choice([2, 3, 4, 5, 6], p=[0.1, 0.3, 0.3, 0.2, 0.1])
            if tamano > len(personas_restantes):
                break
            
            miembros = np.random.choice(list(personas_restantes), tamano, replace=False)
            familias.append(miembros)
            
            # Conectar todos los miembros entre si
            for i in range(tamano):
                for j in range(i+1, tamano):
                    G.add_edge(miembros[i], miembros[j], tipo='familia', peso=2.0)
            
            personas_restantes -= set(miembros)
        
        # 2. Conexiones laborales/escolares
        print("    - Creando conexiones laborales/escolares...")
        
        # Identificar trabajadores (25-65 años)
        trabajadores = datos_demograficos[
            (datos_demograficos['edad'] >= 25) & 
            (datos_demograficos['edad'] <= 65)
        ].index.tolist()
        
        # Crear lugares de trabajo (10-50 personas)
        while len(trabajadores) > 20:
            tamano = np.random.randint(10, 51)
            tamano = min(tamano, len(trabajadores))
            
            miembros = np.random.choice(trabajadores, tamano, replace=False)
            
            # Conectar con probabilidad moderada
            for i in range(tamano):
                for j in range(i+1, tamano):
                    if np.random.random() < 0.2:
                        G.add_edge(miembros[i], miembros[j], tipo='trabajo', peso=1.5)
            
            trabajadores = [p for p in trabajadores if p not in miembros]
        
        # 3. Conexiones comunitarias (por zona de residencia)
        print("    - Creando conexiones comunitarias...")
        
        zonas = datos_demograficos['zona_residencia'].unique()
        for zona in zonas:
            residentes = datos_demograficos[datos_demograficos['zona_residencia'] == zona].index.tolist()
            
            if len(residentes) > 1:
                # Conectar residentes de misma zona con baja probabilidad
                for i in range(len(residentes)):
                    for j in range(i+1, len(residentes)):
                        if np.random.random() < 0.05:
                            G.add_edge(residentes[i], residentes[j], tipo='comunidad', peso=1.0)
        
        # 4. Conexiones aleatorias (contactos casuales)
        print("    - Agregando conexiones aleatorias...")
        
        n_conexiones_aleatorias = n_personas * 2  # Promedio 2 conexiones aleatorias por persona
        for _ in range(n_conexiones_aleatorias):
            i, j = np.random.choice(n_personas, 2, replace=False)
            if not G.has_edge(i, j):
                G.add_edge(i, j, tipo='aleatorio', peso=0.5)
        
        # Calcular metricas de la red
        n_nodos = G.number_of_nodes()
        n_aristas = G.number_of_edges()
        grado_promedio = np.mean([d for n, d in G.degree()])
        
        print(f"  • Red construida: {n_nodos} nodos, {n_aristas} aristas")
        print(f"  • Grado promedio: {grado_promedio:.1f} conexiones/persona")
        print(f"  • Densidad: {nx.density(G):.4f}")
        
        return G
    
    def _generar_datos_ambientales(self, n_dias=180):
        """
        Genera variables ambientales que afectan la transmision
        
        EXPLICACION:
        ------------
        Las enfermedades respiratorias son afectadas por:
        - Temperatura (transmision mayor en frio)
        - Humedad (virus sobreviven mejor en humedad baja)
        - Contaminacion del aire (aumenta susceptibilidad)
        - Precipitacion (afecta comportamiento social)
        
        Estas variables varian estacionalmente y afectan
        la tasa de transmision del virus.
        """
        print("  • Generando datos ambientales...")
        
        # Fechas (6 meses = 180 dias)
        fechas = pd.date_range(start='2026-01-01', periods=n_dias, freq='D')
        
        # Temperatura (estacionalidad anual)
        # EXPLICACION: Mas frio en enero, mas calor en julio
        t = np.arange(n_dias)
        temperatura = 20 + 10 * np.sin(2 * np.pi * t / 365 - np.pi/2)  # Minimo en enero
        
        # Humedad (variacion diaria + estacionalidad)
        humedad = 60 + 20 * np.cos(2