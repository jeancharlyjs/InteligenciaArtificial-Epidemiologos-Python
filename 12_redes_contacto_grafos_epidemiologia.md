# Modulo 12: Redes de Contacto y Grafos en Epidemiologia

## Objetivo del Modulo
Comprender y aplicar teoria de grafos y analisis de redes sociales para modelar la propagacion de enfermedades a traves de contactos entre individuos, identificando individuos clave, comunidades vulnerables y optimizando estrategias de intervencion.

---

## 12.1 Fundamentos de Teoria de Grafos en Epidemiologia

### Importancia de las Redes de Contacto en Propagacion de Enfermedades

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

print("REDES DE CONTACTO Y GRAFOS EN EPIDEMIOLOGIA")
print("=" * 70)

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
```

---

## 12.2 Sistema de Modelado de Redes Epidemiologicas

### Clase para Creacion y Analisis de Redes de Contacto

```python
class RedContactosEpidemiologica:
    """
    Sistema completo para modelado y analisis de redes de contacto
    
    Caracteristicas:
    1. Generacion de redes realistas con estructura comunitaria
    2. Simulacion de propagacion en redes
    3. Identificacion de individuos clave (superpropagadores)
    4. Analisis de comunidades y vulnerabilidad
    5. Optimizacion de estrategias de vacunacion
    """
    
    def __init__(self):
        self.red = None
        self.atributos_nodos = {}
        self.atributos_aristas = {}
        self.metricas_red = {}
        self.simulaciones = {}
        
    def generar_red_contacto_realista(self, n_personas=1000, seed=42):
        """
        Genera una red de contacto realista con estructura comunitaria
        
        EXPLICACION:
        ------------
        Las redes sociales reales no son aleatorias sino que tienen:
        1. Estructura comunitaria (familias, escuelas, trabajos)
        2. Distribucion de grado heterogenea (algunos tienen muchos contactos)
        3. Coeficiente de agrupamiento alto (amigos de amigos se conocen)
        4. Distancias cortas (seis grados de separacion)
        
        Este metodo genera una red que simula una poblacion real con:
        - Familias (grupos pequenos muy conectados)
        - Escuelas/trabajos (grupos medianos)
        - Comunidades (grupos grandes)
        - Conexiones aleatorias (contactos casuales)
        
        Parametros:
        -----------
        n_personas : int
            Numero de personas (nodos) en la red
        seed : int
            Semilla para reproducibilidad
        
        Retorna:
        --------
        networkx.Graph : Grafo de la red generada
        """
        print(f"\nGENERANDO RED DE CONTACTO REALISTA ({n_personas} personas)")
        print("=" * 60)
        
        np.random.seed(seed)
        
        # Crear grafo vacio
        G = nx.Graph()
        
        # Agregar nodos (personas)
        personas = list(range(n_personas))
        G.add_nodes_from(personas)
        
        # ASIGNACION: Atributos demograficos a cada persona
        print("Asignando atributos demograficos...")
        
        # Edad (distribucion realista)
        edades = np.random.normal(40, 20, n_personas).clip(0, 100)
        
        # Tipo de persona (niño, estudiante, trabajador, adulto mayor)
        tipos = []
        for edad in edades:
            if edad < 18:
                tipos.append('nino')
            elif edad < 25:
                tipos.append('estudiante')
            elif edad < 65:
                tipos.append('trabajador')
            else:
                tipos.append('adulto_mayor')
        
        # Numero de contactos esperado (depende de tipo y edad)
        contactos_esperados = []
        for i, (edad, tipo) in enumerate(zip(edades, tipos)):
            if tipo == 'nino':
                base = 15 + edad/2  # Mas contactos al crecer
            elif tipo == 'estudiante':
                base = 30 + np.random.poisson(10)  # Muchos contactos
            elif tipo == 'trabajador':
                base = 20 + np.random.exponential(5)  # Contactos laborales
            else:  # adulto_mayor
                base = 10 + np.random.uniform(0, 5)  # Menos contactos
            
            # Variabilidad individual
            contactos_esperados.append(int(np.clip(base, 5, 100)))
        
        # Almacenar atributos en el grafo
        for i in range(n_personas):
            G.nodes[i]['edad'] = edades[i]
            G.nodes[i]['tipo'] = tipos[i]
            G.nodes[i]['contactos_esperados'] = contactos_esperados[i]
            G.nodes[i]['estado'] = 'susceptible'  # Estado epidemiologico inicial
        
        # CONSTRUCCION: Crear comunidades (estructura jerarquica)
        print("Construyendo estructura comunitaria...")
        
        # Nivel 1: Familias (grupos de 2-6 personas)
        familias = []
        personas_sin_familia = set(personas)
        
        while len(personas_sin_familia) > 0:
            # Tamano de familia (distribucion realista)
            tamano_familia = np.random.choice([2, 3, 4, 5, 6], p=[0.1, 0.3, 0.3, 0.2, 0.1])
            tamano_familia = min(tamano_familia, len(personas_sin_familia))
            
            if tamano_familia < 2:
                break
            
            # Seleccionar miembros de familia
            miembros = np.random.choice(list(personas_sin_familia), tamano_familia, replace=False)
            familias.append(miembros)
            
            # Conectar todos los miembros entre si (grafo completo)
            for i in range(len(miembros)):
                for j in range(i+1, len(miembros)):
                    G.add_edge(miembros[i], miembros[j], tipo='familia', peso=2.0)
            
            # Remover de personas sin familia
            personas_sin_familia -= set(miembros)
        
        print(f"  - Familias creadas: {len(familias)}")
        
        # Nivel 2: Escuelas (para ninos y estudiantes)
        print("Creando escuelas...")
        
        # Identificar ninos y estudiantes
        ninos_estudiantes = [i for i in personas if G.nodes[i]['tipo'] in ['nino', 'estudiante']]
        
        # Crear escuelas (grupos de 20-40 personas)
        escuelas = []
        while len(ninos_estudiantes) > 0:
            tamano_escuela = np.random.randint(20, 41)
            tamano_escuela = min(tamano_escuela, len(ninos_estudiantes))
            
            if tamano_escuela < 10:
                break
            
            miembros = np.random.choice(ninos_estudiantes, tamano_escuela, replace=False)
            escuelas.append(miembros)
            
            # Conectar miembros con probabilidad alta
            for i in range(len(miembros)):
                for j in range(i+1, len(miembros)):
                    if np.random.random() < 0.3:  # 30% de probabilidad de conexion
                        G.add_edge(miembros[i], miembros[j], tipo='escuela', peso=1.5)
            
            ninos_estudiantes = [p for p in ninos_estudiantes if p not in miembros]
        
        print(f"  - Escuelas creadas: {len(escuelas)}")
        
        # Nivel 3: Lugares de trabajo (para trabajadores)
        print("Creando lugares de trabajo...")
        
        trabajadores = [i for i in personas if G.nodes[i]['tipo'] == 'trabajador']
        
        # Crear trabajos (grupos de 10-50 personas)
        trabajos = []
        while len(trabajadores) > 0:
            tamano_trabajo = np.random.randint(10, 51)
            tamano_trabajo = min(tamano_trabajo, len(trabajadores))
            
            if tamano_trabajo < 5:
                break
            
            miembros = np.random.choice(trabajadores, tamano_trabajo, replace=False)
            trabajos.append(miembros)
            
            # Conectar miembros con probabilidad media
            for i in range(len(miembros)):
                for j in range(i+1, len(miembros)):
                    if np.random.random() < 0.2:  # 20% de probabilidad de conexion
                        G.add_edge(miembros[i], miembros[j], tipo='trabajo', peso=1.2)
            
            trabajadores = [p for p in trabajadores if p not in miembros]
        
        print(f"  - Lugares de trabajo creados: {len(trabajos)}")
        
        # Nivel 4: Comunidades (barrios/vecindarios)
        print("Creando comunidades...")
        
        # Dividir poblacion en comunidades geograficas
        n_comunidades = max(1, n_personas // 100)
        comunidades = np.array_split(personas, n_comunidades)
        
        for idx, comunidad in enumerate(comunidades):
            if len(comunidad) < 2:
                continue
            
            # Conectar dentro de la comunidad con probabilidad baja
            for i in range(len(comunidad)):
                for j in range(i+1, len(comunidad)):
                    # Probabilidad decrece con tamano de comunidad
                    prob = 0.1 / (len(comunidad) / 50)
                    if np.random.random() < prob:
                        G.add_edge(comunidad[i], comunidad[j], tipo='comunidad', peso=1.0)
        
        print(f"  - Comunidades creadas: {len(comunidades)}")
        
        # Nivel 5: Conexiones aleatorias (contactos casuales)
        print("Agregando conexiones aleatorias...")
        
        conexiones_agregadas = 0
        for i in range(n_personas):
            # Numero de conexiones aleatorias basado en contactos esperados
            contactos_actuales = G.degree(i)
            contactos_faltantes = max(0, G.nodes[i]['contactos_esperados'] - contactos_actuales)
            
            # Intentar agregar conexiones faltantes
            for _ in range(int(contactos_faltantes)):
                # Seleccionar persona aleatoria (no ya conectada)
                posibles = [j for j in personas if j != i and not G.has_edge(i, j)]
                if len(posibles) > 0:
                    j = np.random.choice(posibles)
                    G.add_edge(i, j, tipo='aleatorio', peso=0.5)
                    conexiones_agregadas += 1
        
        print(f"  - Conexiones aleatorias agregadas: {conexiones_agregadas}")
        
        # CALCULO: Metricas basicas de la red
        self._calcular_metricas_basicas(G)
        
        # Almacenar red
        self.red = G
        
        return G
    
    def _calcular_metricas_basicas(self, G):
        """Calcula metricas basicas de la red"""
        print("\nCALCULANDO METRICAS DE LA RED:")
        print("-" * 40)
        
        # Metricas basicas
        n_nodos = G.number_of_nodes()
        n_aristas = G.number_of_edges()
        densidad = nx.density(G)
        
        print(f"Numero de nodos (personas): {n_nodos}")
        print(f"Numero de aristas (conexiones): {n_aristas}")
        print(f"Densidad de la red: {densidad:.4f}")
        print(f"Promedio de conexiones por persona: {2*n_aristas/n_nodos:.1f}")
        
        # Distribucion de grados
        grados = [d for n, d in G.degree()]
        grado_promedio = np.mean(grados)
        grado_max = np.max(grados)
        grado_min = np.min(grados)
        
        print(f"Grado promedio: {grado_promedio:.1f}")
        print(f"Grado maximo: {grado_max}")
        print(f"Grado minimo: {grado_min}")
        
        # Coeficiente de agrupamiento (clustering coefficient)
        # Mide que tan conectados estan los amigos de una persona
        clustering_promedio = nx.average_clustering(G)
        print(f"Coeficiente de agrupamiento promedio: {clustering_promedio:.3f}")
        
        # Diametro y distancia promedio
        if nx.is_connected(G):
            diametro = nx.diameter(G)
            distancia_promedio = nx.average_shortest_path_length(G)
            print(f"Diametro de la red: {diametro}")
            print(f"Distancia promedio entre personas: {distancia_promedio:.2f}")
        else:
            # Para redes no conectadas, usar el componente gigante
            componentes = list(nx.connected_components(G))
            tamano_componentes = [len(c) for c in componentes]
            componente_gigante = max(componentes, key=len)
            G_gigante = G.subgraph(componente_gigante)
            
            diametro = nx.diameter(G_gigante)
            distancia_promedio = nx.average_shortest_path_length(G_gigante)
            
            print(f"La red tiene {len(componentes)} componentes")
            print(f"Tamano del componente gigante: {len(componente_gigante)} ({len(componente_gigante)/n_nodos*100:.1f}%)")
            print(f"Diametro del componente gigante: {diametro}")
            print(f"Distancia promedio en componente gigante: {distancia_promedio:.2f}")
        
        # Centralidad de grado (identificar personas mas conectadas)
        centralidad_grado = nx.degree_centrality(G)
        top_5_grado = sorted(centralidad_grado.items(), key=lambda x: x[1], reverse=True)[:5]
        
        print("\nTOP 5 PERSONAS MAS CONECTADAS (centralidad de grado):")
        for persona, centralidad in top_5_grado:
            grado = G.degree(persona)
            tipo = G.nodes[persona]['tipo']
            edad = G.nodes[persona]['edad']
            print(f"  Persona {persona}: {grado} conexiones, {tipo}, {edad:.0f} anos, centralidad: {centralidad:.3f}")
        
        # Almacenar metricas
        self.metricas_red = {
            'n_nodos': n_nodos,
            'n_aristas': n_aristas,
            'densidad': densidad,
            'grado_promedio': grado_promedio,
            'grado_max': grado_max,
            'grado_min': grado_min,
            'clustering_promedio': clustering_promedio,
            'diametro': diametro if 'diametro' in locals() else None,
            'distancia_promedio': distancia_promedio if 'distancia_promedio' in locals() else None,
            'top_conectados': top_5_grado
        }
    
    def visualizar_red(self, layout='spring', mostrar_etiquetas=False, tamano_figura=(12, 10)):
        """
        Visualiza la red de contacto
        
        EXPLICACION:
        ------------
        La visualizacion de redes ayuda a entender:
        1. Estructura comunitaria (grupos de nodos)
        2. Individuos altamente conectados (hubs)
        3. Puentes entre comunidades
        4. Distribucion espacial de conexiones
        
        Diferentes layouts muestran diferentes aspectos:
        - spring: Muestra estructura de comunidades
        - circular: Enfatiza conexiones
        - kamada_kawai: Minimiza cruce de aristas
        
        Parametros:
        -----------
        layout : str
            Tipo de layout ('spring', 'circular', 'kamada_kawai', 'random')
        mostrar_etiquetas : bool
            Si mostrar etiquetas de nodos
        tamano_figura : tuple
            Tamano de la figura (ancho, alto)
        """
        if self.red is None:
            print("ERROR: Primero debe generar una red")
            return
        
        G = self.red
        
        print(f"\nVISUALIZANDO RED (layout: {layout})")
        print("-" * 40)
        
        # Crear figura
        fig, ax = plt.subplots(figsize=tamano_figura)
        
        # Seleccionar layout
        if layout == 'spring':
            pos = nx.spring_layout(G, seed=42, k=2/np.sqrt(G.number_of_nodes()))
        elif layout == 'circular':
            pos = nx.circular_layout(G)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(G)
        elif layout == 'random':
            pos = nx.random_layout(G, seed=42)
        else:
            print(f"Layout '{layout}' no reconocido, usando spring")
            pos = nx.spring