# Modulo 2: Introduccion a Python para Analisis Epidemiologico

## Objetivo del Modulo
Dominar las herramientas esenciales de Python para el procesamiento, analisis y visualizacion de datos epidemiologicos, estableciendo las bases para implementaciones avanzadas de IA en salud publica.

---

## 2.1 Ecosistema Python para Epidemiologia

### Librerias Fundamentales
```python
# Verificar e importar librerias esenciales
import sys
import importlib

print("ECOSISTEMA PYTHON PARA EPIDEMIOLOGIA")
print("=" * 60)

# EXPLICACION: Lista de librerias esenciales para epidemiologia computacional
# Cada libreria tiene un proposito especifico en el flujo de trabajo epidemiologico
librerias_esenciales = {
    'numpy': 'Calculos numericos y algebra lineal (fundamental para modelos matematicos)',
    'pandas': 'Manipulacion de datos tabulares (datos de pacientes, casos, variables)',
    'matplotlib': 'Visualizacion basica (graficos de casos, tendencias, distribuciones)',
    'seaborn': 'Visualizacion estadistica (graficos avanzados, heatmaps, pairplots)',
    'scipy': 'Algoritmos cientificos (estadisticas, optimizacion, ecuaciones diferenciales)',
    'statsmodels': 'Modelado estadistico (regresiones, series temporales, pruebas)',
    'scikit-learn': 'Machine Learning (clasificacion, regresion, clustering)',
    'networkx': 'Analisis de redes (modelos de contacto, propagacion en redes)',
    'plotly': 'Visualizacion interactiva (dashboards, graficos dinamicos)',
    'geopandas': 'Analisis espacial (mapas epidemiologicos, distribucion geografica)'
}

# VERIFICACION: Comprobar que las librerias estan instaladas
print("\nVERIFICACION DE LIBRERIAS INSTALADAS:")
print("-" * 40)
print("OBJETIVO: Asegurar que tenemos todas las herramientas necesarias")
print("para el analisis epidemiologico completo")
print("-" * 40)

librerias_faltantes = []
for lib, desc in librerias_esenciales.items():
    try:
        importlib.import_module(lib)
        print(f"✅ {lib:15} - {desc}")
    except ImportError:
        print(f"❌ {lib:15} - NO INSTALADA")
        librerias_faltantes.append(lib)

# RECOMENDACION: Instalacion de librerias faltantes
if librerias_faltantes:
    print(f"\n⚠️  LIBRERIAS FALTANTES DETECTADAS: {len(librerias_faltantes)}")
    print("Para instalarlas, ejecuta en la terminal:")
    for lib in librerias_faltantes:
        print(f"  pip install {lib}")
    print("\nNOTA: Algunas librerias pueden requerir instalacion adicional")
    print("      (ej: geopandas necesita dependencias del sistema)")
else:
    print("\n✅ TODAS LAS LIBRERIAS ESENCIALES ESTAN INSTALADAS")
    print("   Listo para comenzar el analisis epidemiologico")

# VERSIONES: Mostrar versiones de Python y librerias clave
print(f"\nINFORMACION DEL SISTEMA:")
print("-" * 40)
print(f"Python: {sys.version}")

# Intentar mostrar versiones de librerias clave
librerias_version = ['numpy', 'pandas', 'matplotlib', 'scipy']
for lib in librerias_version:
    try:
        modulo = importlib.import_module(lib)
        if hasattr(modulo, '__version__'):
            print(f"{lib:15} : {modulo.__version__}")
    except:
        print(f"{lib:15} : Version no disponible")
```

---

## 2.2 Manipulacion de Datos Epidemiologicos con Pandas

### Sistema de Gestion de Datos de Salud
```python
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class GestorDatosEpidemiologicos:
    """
    Sistema completo para gestion de datos epidemiologicos
    
    EXPLICACION:
    ------------
    En epidemiologia, los datos suelen venir en formatos diversos y desorganizados.
    Esta clase proporciona herramientas para:
    
    1. CARGAR datos de diferentes fuentes (CSV, Excel, APIs, bases de datos)
    2. LIMPIAR datos (valores faltantes, errores, inconsistencias)
    3. TRANSFORMAR datos (crear nuevas variables, agrupar, filtrar)
    4. ANALIZAR datos (estadisticas descriptivas, tendencias, patrones)
    5. EXPORTAR resultados (reportes, visualizaciones, datos procesados)
    
    Ejemplos de datos epidemiologicos:
    - Registros de casos (fecha, ubicacion, sintomas, diagnostico)
    - Datos de laboratorio (resultados de pruebas, valores clinicos)
    - Informacion demografica (edad, sexo, comorbilidades)
    - Variables ambientales (temperatura, humedad, contaminacion)
    """
    
    def __init__(self):
        """
        Inicializa el gestor de datos epidemiologicos
        
        EXPLICACION:
        ------------
        Configuramos las estructuras de datos que almacenaran:
        - self.datos: DataFrame principal con todos los registros
        - self.metadatos: Informacion sobre las variables y su significado
        - self.estadisticas: Metricas calculadas sobre los datos
        - self.problemas_deteccion: Errores y anomalias encontradas
        """
        self.datos = None
        self.metadatos = {}
        self.estadisticas = {}
        self.problemas_deteccion = []
        
        print("Gestor de Datos Epidemiologicos inicializado")
        print("Listo para cargar, limpiar y analizar datos de salud")
    
    def cargar_datos_simulados(self, n_pacientes=1000):
        """
        Carga dataset epidemiologico simulado
        
        EXPLICACION:
        ------------
        En la practica real, los datos vienen de sistemas de vigilancia,
        hospitales, laboratorios, etc. Para propositos de aprendizaje,
        generamos datos simulados que replican las caracteristicas de
        datos epidemiologicos reales:
        
        Caracteristicas de datos reales que simulamos:
        1. Valores faltantes (missing data) - comun en registros medicos
        2. Errores de digitacion (typos) - en nombres, fechas, valores
        3. Inconsistencias - fechas imposibles, valores fuera de rango
        4. Distribuciones realistas - edades, enfermedades, regiones
        5. Correlaciones - entre variables (ej: edad y comorbilidades)
        
        Parametros:
        -----------
        n_pacientes : int
            Numero de pacientes a simular (default: 1000)
        
        Retorna:
        --------
        pandas.DataFrame : Dataset simulado listo para analisis
        """
        print(f"\nGENERANDO DATASET EPIDEMIOLOGICO SIMULADO ({n_pacientes} pacientes)")
        print("=" * 60)
        print("OBJETIVO: Crear datos realistas para practicar tecnicas de analisis")
        print("-" * 60)
        
        np.random.seed(42)  # Para reproducibilidad
        
        # DEFINICION: Enfermedades bajo vigilancia epidemiologica
        # EXPLICACION: Seleccionamos enfermedades con diferentes patrones:
        # - Transmision vectorial (Dengue, Chikungunya, Zika, Malaria)
        # - Transmision respiratoria (COVID-19, Influenza)
        enfermedades = ['Dengue', 'COVID-19', 'Influenza', 'Chikungunya', 'Zika', 'Malaria']
        
        # DEFINICION: Regiones de salud (division administrativa tipica)
        regiones = ['Metropolitana', 'Norte', 'Sur', 'Este', 'Oeste', 'Central']
        
        # GENERACION: Lista para almacenar todos los registros
        datos = []
        
        print(f"Generando datos para {n_pacientes} pacientes...")
        
        for i in range(n_pacientes):
            # DATOS DEMOGRAFICOS: Informacion basica del paciente
            # EXPLICACION: Generamos datos con distribuciones realistas
            
            # Edad: Distribucion con mas adultos jovenes y adultos mayores
            # Usamos distribucion gamma que es comun en datos demograficos
            edad = int(np.random.gamma(shape=10, scale=4))
            edad = min(edad, 100)  # Limitar edad maxima
            
            # Sexo: Distribucion real (ligeramente mas mujeres)
            sexo = np.random.choice(['M', 'F'], p=[0.48, 0.52])
            
            # ENFERMEDAD: Asignar con probabilidades diferentes
            # EXPLICACION: Algunas enfermedades son mas comunes que otras
            # Dengue y COVID-19 tienen mayor probabilidad en nuestra simulacion
            prob_enfermedades = [0.25, 0.30, 0.15, 0.10, 0.10, 0.10]  # Suma = 1.0
            enfermedad = np.random.choice(enfermedades, p=prob_enfermedades)
            
            # REGION: Distribucion desigual (mas casos en region metropolitana)
            prob_regiones = [0.40, 0.15, 0.15, 0.10, 0.10, 0.10]  # Metropolitana mas poblada
            region = np.random.choice(regiones, p=prob_regiones)
            
            # FECHA: Generar fecha aleatoria en el ultimo ano
            # EXPLICACION: Los casos se distribuyen en el tiempo
            dias_atras = np.random.randint(0, 365)
            fecha_sintomas = datetime.now() - timedelta(days=dias_atras)
            
            # SINTOMAS: Generar sintomas segun la enfermedad
            # EXPLICACION: Diferentes enfermedades tienen diferentes sintomas
            sintomas = self._generar_sintomas(enfermedad)
            
            # GRAVEDAD: Asignar nivel de gravedad (depende de edad y enfermedad)
            # EXPLICACION: Adultos mayores y ciertas enfermedades tienen mayor riesgo
            gravedad = self._calcular_gravedad(edad, enfermedad)
            
            # HOSPITALIZACION: Determinar si requirio hospitalizacion
            # EXPLICACION: Probabilidad aumenta con gravedad y edad
            prob_hospitalizacion = min(0.1 + gravedad * 0.3 + (edad / 100) * 0.4, 0.9)
            hospitalizado = np.random.random() < prob_hospitalizacion
            
            # FALLECIMIENTO: Determinar si fallecio (raro, pero posible)
            # EXPLICACION: Probabilidad muy baja, aumenta con edad y gravedad
            prob_fallecimiento = min(0.01 + gravedad * 0.05 + (edad / 100) * 0.1, 0.3)
            fallecido = np.random.random() < prob_fallecimiento
            
            # INTRODUCIR: Problemas comunes en datos reales
            # EXPLICACION: Los datos reales rara vez son perfectos
            
            # 1. Valores faltantes (5% de probabilidad en algunos campos)
            if np.random.random() < 0.05:
                edad = None  # Edad no registrada
            
            # 2. Errores de digitacion (2% de probabilidad)
            if np.random.random() < 0.02:
                # Error comun: intercambiar M/F
                sexo = 'H' if sexo == 'M' else 'M' if sexo == 'F' else sexo
            
            # 3. Fechas imposibles (1% de probabilidad)
            if np.random.random() < 0.01:
                # Fecha en el futuro
                fecha_sintomas = datetime.now() + timedelta(days=30)
            
            # 4. Valores fuera de rango (3% de probabilidad)
            if np.random.random() < 0.03 and edad is not None:
                edad = edad + 100  # Edad imposible (>100)
            
            # Crear registro del paciente
            registro = {
                'id_paciente': f"P{str(i+1).zfill(6)}",
                'fecha_sintomas': fecha_sintomas,
                'enfermedad': enfermedad,
                'edad': edad,
                'sexo': sexo,
                'region': region,
                'sintomas': ', '.join(sintomas),
                'gravedad': gravedad,
                'hospitalizado': hospitalizado,
                'fallecido': fallecido,
                'fecha_registro': datetime.now()
            }
            
            datos.append(registro)
        
        # CONVERSION: Lista de diccionarios a DataFrame de pandas
        # EXPLICACION: DataFrame es la estructura principal de pandas
        # para manipulacion y analisis de datos tabulares
        df = pd.DataFrame(datos)
        
        # ALMACENAMIENTO: Guardar en el objeto
        self.datos = df
        
        # METADATOS: Documentar las variables
        self.metadatos = {
            'id_paciente': 'Identificador unico del paciente',
            'fecha_sintomas': 'Fecha de inicio de sintomas',
            'enfermedad': 'Enfermedad diagnosticada',
            'edad': 'Edad del paciente en anos (puede tener valores faltantes)',
            'sexo': 'Sexo biologico (M: Masculino, F: Femenino)',
            'region': 'Region de salud donde se registro el caso',
            'sintomas': 'Lista de sintomas presentados',
            'gravedad': 'Nivel de gravedad (1: Leve, 2: Moderado, 3: Grave, 4: Critico)',
            'hospitalizado': 'Indica si el paciente requirio hospitalizacion',
            'fallecido': 'Indica si el paciente fallecio',
            'fecha_registro': 'Fecha en que se registro el caso en el sistema'
        }
        
        # ESTADISTICAS: Calcular metricas iniciales
        self._calcular_estadisticas_iniciales()
        
        print(f"\n✅ DATASET GENERADO EXITOSAMENTE")
        print("-" * 40)
        print(f"Pacientes simulados: {len(df)}")
        print(f"Variables: {len(df.columns)}")
        print(f"Periodo cubierto: {df['fecha_sintomas'].min().date()} a {df['fecha_sintomas'].max().date()}")
        print(f"Enfermedades incluidas: {', '.join(enfermedades)}")
        
        return df
    
    def _generar_sintomas(self, enfermedad):
        """
        Genera sintomas especificos para cada enfermedad
        
        EXPLICACION:
        ------------
        Cada enfermedad tiene un perfil sintomatico caracteristico.
        Esta funcion simula los sintomas que reportaria un paciente
        con una enfermedad especifica, basado en conocimiento clinico.
        
        Parametros:
        -----------
        enfermedad : str
            Nombre de la enfermedad
        
        Retorna:
        --------
        list : Lista de sintomas
        """
        # DICCIONARIO: Sintomas por enfermedad
        # EXPLICACION: Basado en guias clinicas y experiencia epidemiologica
        sintomas_por_enfermedad = {
            'Dengue': ['Fiebre', 'Dolor cabeza', 'Dolor muscular', 'Dolor articular', 
                      'Erupcion cutanea', 'Nauseas', 'Fatiga'],
            'COVID-19': ['Fiebre', 'Tos', 'Dificultad respirar', 'Perdida olfato', 
                        'Perdida gusto', 'Fatiga', 'Dolor garganta'],
            'Influenza': ['Fiebre', 'Tos', 'Dolor garganta', 'Congestion nasal', 
                         'Dolor muscular', 'Dolor cabeza', 'Fatiga'],
            'Chikungunya': ['Fiebre', 'Dolor articular intenso', 'Dolor muscular', 
                           'Dolor cabeza', 'Erupcion cutanea', 'Fatiga'],
            'Zika': ['Fiebre leve', 'Erupcion cutanea', 'Dolor articular', 
                    'Conjuntivitis', 'Dolor muscular', 'Dolor cabeza'],
            'Malaria': ['Fiebre alta', 'Escalofrios', 'Sudoracion', 'Dolor cabeza', 
                       'Nauseas', 'Vomitos', 'Dolor muscular']
        }
        
        # Obtener sintomas base para la enfermedad
        sintomas_base = sintomas_por_enfermedad.get(enfermedad, ['Fiebre', 'Malestar general'])
        
        # Seleccionar 3-5 sintomas aleatorios (pacientes no reportan todos)
        n_sintomas = np.random.randint(3, min(6, len(sintomas_base) + 1))
        sintomas_seleccionados = np.random.choice(sintomas_base, n_sintomas, replace=False)
        
        return list(sintomas_seleccionados)
    
    def _calcular_gravedad(self, edad, enfermedad):
        """
        Calcula nivel de gravedad basado en edad y enfermedad
        
        EXPLICACION:
        ------------
        La gravedad de una enfermedad depende de:
        1. Edad del paciente (mayor edad = mayor riesgo)
        2. Tipo de enfermedad (algunas son mas severas)
        3. Factores aleatorios (variabilidad individual)
        
        Escala de gravedad:
        1: Leve (sintomas minimos, no interfiere con actividades)
        2: Moderado (sintomas significativos, alguna interferencia)
        3: Grave (sintomas severos, requiere atencion medica)
        4: Critico (amenaza vital, requiere hospitalizacion)
        
        Parametros:
        -----------
        edad : int
            Edad del paciente (None si no disponible)
        enfermedad : str
            Nombre de la enfermedad
        
        Retorna:
        --------
        int : Nivel de gravedad (1-4)
        """
        # BASE: Gravedad inicial
        gravedad = 1  # Asumir leve por defecto
        
        # FACTOR 1: Edad
        if edad is not None:
            if edad > 70:
                gravedad += 2  # Adultos mayores: +2 niveles
            elif edad > 50:
                gravedad += 1  # Adultos: +1 nivel
            elif edad < 5:
                gravedad += 1  # Ninos pequenos: +1 nivel
        
        # FACTOR 2: Enfermedad
        enfermedades_graves = ['COVID-19', 'Malaria']
        if enfermedad in enfermedades_graves:
            gravedad += 1
        
        # FACTOR 3: Aleatoriedad (variabilidad individual)
        # EXPLICACION: Incluso con misma edad y enfermedad,
        # diferentes personas tienen diferentes respuestas
        ajuste_aleatorio = np.random.choice([-1, 0, 0, 1, 1])  # Mas probable aumentar
        gravedad += ajuste_aleatorio
        
        # LIMITAR: Asegurar que este en rango 1-4
        gravedad = max(1, min(4, gravedad))
        
        return gravedad
    
    def _calcular_estadisticas_iniciales(self):
        """
        Calcula estadisticas descriptivas basicas del dataset
        
        EXPLICACION:
        ------------
        Las estadisticas descriptivas son el primer paso en cualquier
        analisis epidemiologico. Nos permiten entender:
        
        1. Distribucion de casos por enfermedad
        2. Caracteristicas demograficas de la poblacion
        3. Tasas de hospitalizacion y mortalidad
        4. Calidad de los datos (valores faltantes, errores)
        
        Estas estadisticas guian los proximos pasos del analisis
        y ayudan a identificar problemas en los datos.
        """
        if self.datos is None:
            print("ADVERTENCIA: No hay datos para calcular estadisticas")
            return
        
        df = self.datos
        
        print("\n📊 ESTADISTICAS DESCRIPTIVAS DEL DATASET")
        print("=" * 60)
        
        # 1. Distribucion por enfermedad
        print("\n1. DISTRIBUCION POR ENFERMEDAD:")
        print("-" * 40)
        distribucion_enfermedad = df['enfermedad'].value_counts()
        for enfermedad, count in distribucion_enfermedad.items():
            porcentaje = count / len(df) * 100
            print(f"  {enfermedad:15} : {count:4d} casos ({porcentaje:5.1f}%)")
        
        # 2. Estadisticas demograficas
        print("\n2. ESTADISTICAS DEMOGRAFICAS:")
        print("-" * 40)
        
        # Edad (si hay datos)
        if df['edad'].notna().any():
            edad_media = df['edad'].mean()
            edad_std = df['edad'].std()
            edad_min = df['edad'].min()
            edad_max = df['edad'].max()
            n_faltantes = df['edad'].isna().sum()
            
            print(f"  Edad promedio: {edad_media:.1f} ± {edad_std:.1f} anos")
            print(f"  Rango: {edad_min:.0f} - {edad_max:.0f} anos")
            print(f"  Valores faltantes: {n_faltantes} ({n_faltantes/len(df)*100:.1f}%)")
        else:
            print("  Edad: No hay datos disponibles")
        
        # Sexo
        distribucion_sexo = df['sexo'].value_counts()
        print(f"  Sexo: ", end="")
        for sexo, count in distribucion_sexo.items():
            porcentaje = count / len(df) * 100
            print(f"{sexo}: {count} ({porcentaje:.1f}%)  ", end="")
        print()
        
        # 3. Indicadores de salud publica
        print("\n3. INDICADORES DE SALUD PUBLICA:")
        print("-" * 40)
        
        # Tasa de hospitalizacion
        n_hospitalizados = df['hospitalizado'].sum()
        tasa_hospitalizacion = n_hospitalizados / len(df) * 100
        print(f"  Hospitalizaciones: {n_hospitalizados} ({tasa_hospitalizacion:.1f}%)")
        
        # Tasa de mortalidad
        n_fallecidos = df['fallecido'].sum()
        tasa_mortalidad = n_fallecidos / len(df) * 100
        print(f"  Fallecimientos: {n_fallecidos} ({tasa_mortalidad:.1f}%)")
        
        # Distribucion de gravedad
        print(f"  Distribucion de gravedad:")
        for nivel in range(1, 5):
            n_casos = (df['gravedad'] == nivel).sum()
            porcentaje = n_casos / len(df) * 100
            nivel_desc = {1: 'Leve', 2: 'Moderado', 3: 'Grave', 4: 'Critico'}
            print(f"    Nivel {nivel} ({nivel_desc[nivel]}): {n_casos} ({porcentaje:.1f}%)")
        
        # 4. Calidad de datos
        print("\n4. CALIDAD DE DATOS:")
        print("-" * 40)
        
        total_celdas = len(df) * len(df.columns)
        celdas_faltantes = df.isna().sum().sum()
        porcentaje_faltantes = celdas_faltantes / total_celdas * 100
        
        print(f"  Celdas totales: {total_celdas}")
        print(f"  Valores faltantes: {celdas_faltantes} ({porcentaje_faltantes:.1f}%)")
        
        # Variables con mas valores faltantes
        faltantes_por_columna = df.isna().sum()
        if faltantes_por_columna.max() > 0:
            print(f"  Variables con valores faltantes:")
            for columna, faltantes in faltantes_por_columna[faltantes_por_columna > 0].items():
                porcentaje = faltantes / len(df) * 100
                print(f"    {columna}: {faltantes} ({porcentaje:.1f}%)")
        
        # Almacenar estadisticas
        self.estadisticas = {
            'distribucion_enfermedad': distribucion_enfermedad.to_dict(),
            'edad': {
                'media': edad_media if 'edad_media' in locals() else None,
                'std': edad_std if 'edad_std' in locals() else None,
                'min': edad_min if 'edad_min' in locals() else None,
                'max': edad_max if 'edad_max' in locals() else None,
                'faltantes': n_faltantes if 'n_faltantes' in locals() else None
            },
            'sexo': distribucion_sexo.to_dict(),
            'indicadores_salud': {
                'hospitalizaciones': n_hospitalizados,
                'tasa_hospitalizacion': tasa_hospitalizacion,
                'fallecimientos': n_fallecidos,
                'tasa_mortalidad': tasa_mortalidad
            },
            'calidad_datos': {
                'total_celdas': total_celdas,
                'celdas_faltantes': celdas_faltantes,
                'porcentaje_faltantes': porcentaje_faltantes
            }
        }
    
    def limpiar_datos(self):
        """
        Realiza limpieza basica de los datos epidemiologicos
        
        EXPLICACION:
        ------------
        La limpieza de datos es crucial en epidemiologia porque:
        1. Datos sucios llevan a conclusiones incorrectas
        2. Los modelos predictivos fallan con datos de mala calidad
        3. Las decisiones de salud publica deben basarse en datos confiables
        
        Esta funcion realiza:
        1. Correccion de errores obvios
        2. Manejo de valores faltantes
        3. Deteccion y correccion de outliers
        4. Estandarizacion de formatos
        """
        if self.datos is None:
            print("ERROR: Primero debe cargar datos")
            return None
        
        df = self.datos.copy()
        problemas_corregidos = []
        
        print("\n🧹 LIMPIANDO DATOS EPIDEMIOLOGICOS")
        print("=" * 60)
        
        # 1. CORRECCION: Errores en variable sexo
        # EXPLICACION: Valores como 'H', 'h', 'MASCULINO' deben ser 'M'
        valores_validos_sexo = {'M', 'F'}
        valores_incorrectos = set(df['sexo'].unique()) - valores_validos_sexo
        
        if valores_incorrectos:
            print(f"  • Corrigiendo valores incorrectos en 'sexo': {valores_incorrectos}")
            
            # Mapeo de correcciones comunes
            mapeo_correcciones = {
                'H': 'M', 'h': 'M', 'MASCULINO': 'M', 'masculino': 'M',
                'FEMENINO': 'F', 'femenino': 'F', 'MUJER': 'F', 'mujer': 'F'
            }
            
            n_corregidos = 0
            for valor_incorrecto in valores_incorrectos:
                if valor_incorrecto in mapeo_correcciones:
                    mascara = df['sexo'] == valor_incorrecto
                    df.loc[mascara, 'sexo'] = mapeo_correcciones[valor_incorrecto]
                    n_corregidos += mascara.sum()
            
            problemas_corregidos.append(f"Sexo: {n_corregidos} valores corregidos")
        
        # 2. CORRECCION: Edades imposibles
        # EXPLICACION: Edades fuera del rango 0-120 son probablemente errores
        if 'edad' in df.columns and df['edad'].notna().any():
            mascara_edad_invalida = (df['edad'] < 0) | (df['edad'] > 120)
            n_edades_invalidas = mascara_edad_invalida.sum()
            
            if n_edades_invalidas > 0:
                print(f"  • Detectadas {n_edades_invalidas} edades fuera de rango (0-120)")
                
                # Estrategia: Reemplazar con valor faltante
                df.loc[mascara_edad_invalida, 'edad'] = np.nan
                
                problemas_corregidos.append(f"Edad: {n_edades_invalidas} valores fuera de rango marcados como faltantes")
        
        # 3. CORRECCION: Fechas imposibles (en el futuro)
        # EXPLICACION: Fechas de sintomas despues de la fecha actual son errores
        hoy = datetime.now()
        mascara_fecha_futura = df['fecha_sintomas'] > hoy
        

                'enfermedad': enfermedad,
                'edad': edad,
                'sexo': sexo,
                'region': region,
                'sintomas': ', '.join(sintomas),
                'gravedad': gravedad,
                'hospitalizado': hospitalizado,
                'fallecido': fallecido,
                'fecha_registro': datetime.now()
            }
            
            datos.append(registro)
        
        # CONVERSION: Lista de diccionarios a DataFrame de pandas
        # EXPLICACION: DataFrame es la estructura principal de pandas
        # para manipulacion y analisis de datos tabulares
        df = pd.DataFrame(datos)
        
        # ALMACENAMIENTO: Guardar en el objeto
        self.datos = df
        
        # METADATOS: Documentar las variables
        self.metadatos = {
            'id_paciente': 'Identificador unico del paciente',
            'fecha_sintomas': 'Fecha de inicio de sintomas',
            'enfermedad': 'Enfermedad diagnosticada',
            'edad': 'Edad del paciente en anos (puede tener valores faltantes)',
            'sexo': 'Sexo biologico (M: Masculino, F: Femenino)',
            'region': 'Region de salud donde se registro el caso',
            'sintomas': 'Lista de sintomas presentados',
            'gravedad': 'Nivel de gravedad (1: Leve, 2: Moderado, 3: Grave, 4: Critico)',
            'hospitalizado': 'Indica si el paciente requirio hospitalizacion',
            'fallecido': 'Indica si el paciente fallecio',
            'fecha_registro': 'Fecha en que se registro el caso en el sistema'
        }
        
        # ESTADISTICAS: Calcular metricas iniciales
        self._calcular_estadisticas_iniciales()
        
        print(f"\n✅ DATASET GENERADO EXITOSAMENTE")
        print("-" * 40)
        print(f"Pacientes simulados: {len(df)}")
        print(f"Variables: {len(df.columns)}")
        print(f"Periodo cubierto: {df['fecha_sintomas'].min().date()} a {df['fecha_sintomas'].max().date()}")
        print(f"Enfermedades incluidas: {', '.join(enfermedades)}")
        
        return df
    
    def _generar_sintomas(self, enfermedad):
        """
        Genera sintomas especificos para cada enfermedad
        
        EXPLICACION:
        ------------
        Cada enfermedad tiene un perfil sintomatico caracteristico.
        Esta funcion simula los sintomas que reportaria un paciente
        con una enfermedad especifica, basado en conocimiento clinico.
        
        Parametros:
        -----------
        enfermedad : str
            Nombre de la enfermedad
        
        Retorna:
        --------
        list : Lista de sintomas
        """
        # DICCIONARIO: Sintomas por enfermedad
        # EXPLICACION: Basado en guias clinicas y experiencia epidemiologica
        sintomas_por_enfermedad = {
            'Dengue': ['Fiebre', 'Dolor cabeza', 'Dolor muscular', 'Dolor articular', 
                      'Erupcion cutanea', 'Nauseas', 'Fatiga'],
            'COVID-19': ['Fiebre', 'Tos', 'Dificultad respirar', 'Perdida olfato', 
                        'Perdida gusto', 'Fatiga', 'Dolor garganta'],
            'Influenza': ['Fiebre', 'Tos', 'Dolor garganta', 'Congestion nasal', 
                         'Dolor muscular', 'Dolor cabeza', 'Fatiga'],
            'Chikungunya': ['Fiebre', 'Dolor articular intenso', 'Dolor muscular', 
                           'Dolor cabeza', 'Erupcion cutanea', 'Fatiga'],
            'Zika': ['Fiebre leve', 'Erupcion cutanea', 'Dolor articular', 
                    'Conjuntivitis', 'Dolor muscular', 'Dolor cabeza'],
            'Malaria': ['Fiebre alta', 'Escalofrios', 'Sudoracion', 'Dolor cabeza', 
                       'Nauseas', 'Vomitos', 'Dolor muscular']
        }
        
        # Obtener sintomas base para la enfermedad
        sintomas_base = sintomas_por_enfermedad.get(enfermedad, ['Fiebre', 'Malestar general'])
        
        # Seleccionar 3-5 sintomas aleatorios (pacientes no reportan todos)
        n_sintomas = np.random.randint(3, min(6, len(sintomas_base) + 1))
        sintomas_seleccionados = np.random.choice(sintomas_base, n_s