# Modulo 1: Fundamentos de Epidemiologia Computacional

## Objetivo del Modulo
Comprender los principios fundamentales de la epidemiologia computacional, establecer la base matematica para modelos epidemiologicos y desarrollar habilidades para traducir conceptos epidemiologicos en representaciones computacionales.

---

## 1.1 Que es la Epidemiologia Computacional?

### Definicion Conceptual
La **epidemiologia computacional** es la interseccion de tres disciplinas:

```
Epidemiologia Computacional = 
  Epidemiologia Tradicional + 
  Ciencias de la Computacion + 
  Matematicas Aplicadas
```

### Aplicaciones Practicas
1. **Modelado de brotes**: Simulacion de propagacion de enfermedades
2. **Prediccion de tendencias**: Anticipacion de casos futuros
3. **Evaluacion de intervenciones**: Analisis de impacto de medidas de control
4. **Optimizacion de recursos**: Asignacion eficiente en salud publica
5. **Deteccion temprana**: Identificacion de brotes emergentes

### Ejemplo Historico: Modelado de la Pandemia de COVID-19
```python
# Importar librerias fundamentales
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import odeint

print("EPIDEMIOLOGIA COMPUTACIONAL - MODULO 1")
print("=" * 60)

# EXPLICACION: Importamos las librerias esenciales para epidemiologia computacional
# - numpy: Para calculos numericos y algebra lineal (fundamental para modelos)
# - pandas: Para manipulacion y analisis de datos tabulares (datos epidemiologicos)
# - matplotlib: Para visualizacion de resultados (comunicacion cientifica)
# - scipy.integrate: Para resolver ecuaciones diferenciales (modelos SIR, SEIR)
# - odeint: Funcion especifica para integrar ecuaciones diferenciales ordinarias

print("Librerias cargadas correctamente para analisis epidemiologico")
print("Listo para comenzar con los fundamentos computacionales")
```

---

## 1.2 Conceptos Epidemiologicos Fundamentales

### Variables Epidemiologicas Clave

#### 1. Incidencia y Prevalencia
```python
def calcular_indicadores_epidemiologicos(casos_nuevos, casos_existentes, poblacion, periodo_dias):
    """
    Calcula indicadores epidemiologicos basicos
    
    EXPLICACION:
    ------------
    Esta funcion calcula los indicadores mas importantes en epidemiologia:
    - Tasa de incidencia: Nuevos casos por poblacion en riesgo
    - Tasa de prevalencia: Casos existentes en un momento dado
    - Incidencia acumulada: Proporcion de nuevos casos
    - Densidad de incidencia: Tasa ajustada por tiempo
    
    Estos indicadores son fundamentales para:
    1. Monitorear la carga de enfermedad
    2. Detectar brotes tempranamente
    3. Evaluar intervenciones de salud publica
    4. Planificar recursos sanitarios
    
    Parametros:
    -----------
    casos_nuevos : int
        Nuevos casos en el periodo
    casos_existentes : int
        Casos existentes al inicio del periodo
    poblacion : int
        Poblacion total en riesgo
    periodo_dias : int
        Duracion del periodo en dias
    
    Retorna:
    --------
    dict : Diccionario con indicadores calculados
    """
    
    # VALIDACION: Verificar que los datos sean coherentes
    if poblacion <= 0:
        raise ValueError("ERROR: La poblacion debe ser mayor que 0")
        # EXPLICACION: No podemos calcular tasas con poblacion cero o negativa
    
    if casos_nuevos < 0 or casos_existentes < 0:
        raise ValueError("ERROR: Los casos no pueden ser negativos")
        # EXPLICACION: Los casos son conteos, deben ser no negativos
    
    # CALCULO 1: Tasa de Incidencia (por 100,000 habitantes)
    # FORMULA: (casos_nuevos / poblacion) * 100000
    # EXPLICACION: Estandariza la incidencia para comparar entre poblaciones
    tasa_incidencia = (casos_nuevos / poblacion) * 100000
    
    # CALCULO 2: Tasa de Prevalencia Puntual (por 1,000 habitantes)
    # FORMULA: (casos_existentes / poblacion) * 1000
    # EXPLICACION: Mide la carga de enfermedad en un momento especifico
    tasa_prevalencia = (casos_existentes / poblacion) * 1000
    
    # CALCULO 3: Incidencia Acumulada (riesgo)
    # FORMULA: casos_nuevos / (poblacion - casos_existentes)
    # EXPLICACION: Probabilidad de desarrollar la enfermedad en el periodo
    # Nota: Restamos casos existentes porque ya no estan en riesgo
    poblacion_riesgo = poblacion - casos_existentes
    if poblacion_riesgo > 0:
        incidencia_acumulada = casos_nuevos / poblacion_riesgo
    else:
        incidencia_acumulada = 0  # Si toda la poblacion ya esta enferma
    
    # CALCULO 4: Densidad de Incidencia (tasa instantanea)
    # FORMULA: casos_nuevos / (poblacion * periodo_dias / 365)
    # EXPLICACION: Ajusta por tiempo de seguimiento, util en estudios de cohorte
    densidad_incidencia = casos_nuevos / (poblacion * periodo_dias / 365)
    
    # INTERPRETACION: Traducir numeros a conclusiones practicas
    interpretacion = interpretar_indicadores(tasa_incidencia, tasa_prevalencia)
    
    return {
        'tasa_incidencia': tasa_incidencia,
        'tasa_prevalencia': tasa_prevalencia,
        'incidencia_acumulada': incidencia_acumulada,
        'densidad_incidencia': densidad_incidencia,
        'interpretacion': interpretacion
    }

def interpretar_indicadores(tasa_incidencia, tasa_prevalencia):
    """
    Interpreta los indicadores epidemiologicos
    
    EXPLICACION:
    ------------
    Esta funcion traduce valores numericos en categorias descriptivas
    que son utiles para la toma de decisiones en salud publica.
    
    Los umbrales utilizados estan basados en:
    - Guias de la Organizacion Mundial de la Salud (OMS)
    - Practicas estandar en vigilancia epidemiologica
    - Experiencia en brotes previos
    
    Parametros:
    -----------
    tasa_incidencia : float
        Tasa de incidencia por 100,000 habitantes
    tasa_prevalencia : float
        Tasa de prevalencia por 1,000 habitantes
    
    Retorna:
    --------
    str : Interpretacion textual de los indicadores
    """
    interpretaciones = []
    
    # INTERPRETACION DE INCIDENCIA
    # EXPLICACION: Clasificamos segun umbrales epidemiologicos estandar
    if tasa_incidencia < 10:
        interpretaciones.append("INCIDENCIA BAJA: Transmision esporadica")
        # EXPLICACION: Menos de 10 casos por 100,000 - situacion controlada
    elif tasa_incidencia < 50:
        interpretaciones.append("INCIDENCIA MODERADA: Transmision sostenida")
        # EXPLICACION: 10-50 casos por 100,000 - requiere vigilancia activa
    elif tasa_incidencia < 100:
        interpretaciones.append("INCIDENCIA ALTA: Brote en desarrollo")
        # EXPLICACION: 50-100 casos por 100,000 - intervenciones necesarias
    else:
        interpretaciones.append("INCIDENCIA MUY ALTA: BROTE EPIDEMICO")
        # EXPLICACION: Mas de 100 casos por 100,000 - emergencia de salud publica
    
    # INTERPRETACION DE PREVALENCIA
    # EXPLICACION: Clasificamos la carga de enfermedad en la poblacion
    if tasa_prevalencia < 1:
        interpretaciones.append("PREVALENCIA BAJA: Enfermedad rara")
        # EXPLICACION: Menos de 1 caso por 1,000 - enfermedad poco comun
    elif tasa_prevalencia < 5:
        interpretaciones.append("PREVALENCIA MODERADA: Enfermedad comun")
        # EXPLICACION: 1-5 casos por 1,000 - enfermedad de frecuencia media
    else:
        interpretaciones.append("PREVALENCIA ALTA: ENFERMEDAD ENDEMICA")
        # EXPLICACION: Mas de 5 casos por 1,000 - enfermedad establecida
    
    return "; ".join(interpretaciones)

# EJEMPLO PRACTICO: Dengue en una region
print("\nEJEMPLO: INDICADORES EPIDEMIOLOGICOS - DENGUE")
print("=" * 60)

# DATOS: Simulamos datos de un brote de dengue
datos_dengue = {
    'casos_nuevos': 150,      # 150 nuevos casos en el ultimo mes
    'casos_existentes': 320,  # 320 casos activos al inicio del mes
    'poblacion': 50000,       # Poblacion total del municipio
    'periodo_dias': 30        # Periodo de observacion: 30 dias
}

print("DATOS DEL BROTE:")
print("-" * 40)
print(f"Poblacion: {datos_dengue['poblacion']:,} habitantes")
print(f"Casos nuevos (ultimo mes): {datos_dengue['casos_nuevos']}")
print(f"Casos existentes: {datos_dengue['casos_existentes']}")
print(f"Periodo de observacion: {datos_dengue['periodo_dias']} dias")

# CALCULO: Ejecutar la funcion con nuestros datos
resultados = calcular_indicadores_epidemiologicos(**datos_dengue)

print("\nRESULTADOS CALCULADOS:")
print("-" * 40)

# PRESENTACION: Mostrar cada indicador con explicacion
for clave, valor in resultados.items():
    if clave != 'interpretacion':
        # Formatear el nombre del indicador para mejor lectura
        nombre = clave.replace('_', ' ').title()
        
        # Agregar unidades segun el indicador
        if 'incidencia' in clave and 'acumulada' not in clave:
            unidad = "por 100,000 hab"
        elif 'prevalencia' in clave:
            unidad = "por 1,000 hab"
        elif 'acumulada' in clave:
            unidad = "proporcion"
        elif 'densidad' in clave:
            unidad = "casos/persona-ano"
        else:
            unidad = ""
        
        print(f"{nombre:25} : {valor:.2f} {unidad}")

print(f"\nINTERPRETACION: {resultados['interpretacion']}")

# ANALISIS ADICIONAL: Calcular impacto en salud publica
print("\nANALISIS DE IMPACTO EN SALUD PUBLICA:")
print("-" * 40)

# Calcular casos esperados si la tasa se mantiene
casos_esperados_3meses = (resultados['tasa_incidencia'] / 100000) * datos_dengue['poblacion'] * 3
print(f"Casos esperados en 3 meses (si tasa se mantiene): {casos_esperados_3meses:.0f}")

# Calcular recursos necesarios (suponiendo 10% hospitalizacion)
hospitalizaciones_esperadas = casos_esperados_3meses * 0.10
print(f"Hospitalizaciones esperadas (10% de casos): {hospitalizaciones_esperadas:.0f}")

# Recomendaciones basadas en los resultados
print("\nRECOMENDACIONES BASADAS EN LOS INDICADORES:")
print("-" * 40)

if resultados['tasa_incidencia'] > 100:
    print("1. ACTIVAR PROTOCOLO DE EMERGENCIA")
    print("   - Movilizar equipos de respuesta rapida")
    print("   - Incrementar vigilancia epidemiologica")
    print("   - Comunicar riesgo a la poblacion")
elif resultados['tasa_incidencia'] > 50:
    print("1. REFORZAR MEDIDAS DE CONTROL")
    print("   - Intensificar eliminacion de criaderos")
    print("   - Campanas de educacion comunitaria")
    print("   - Monitoreo diario de casos")
else:
    print("1. MANTENER VIGILANCIA RUTINARIA")
    print("   - Continuar con medidas preventivas")
    print("   - Reporte semanal de casos")
    print("   - Educacion preventiva continua")
```

#### 2. Numero Reproductivo Basico (R0)
```python
class NumeroReproductivo:
    """
    Clase para calcular y analizar R0 (Numero Reproductivo Basico)
    
    EXPLICACION:
    ------------
    R0 es el parametro mas importante en epidemiologia de enfermedades infecciosas.
    Representa el numero promedio de personas que un individuo infectado
    contagia durante su periodo infeccioso, en una poblacion completamente susceptible.
    
    Interpretacion de R0:
    - R0 < 1: La enfermedad desaparecera
    - R0 = 1: La enfermedad sera endemica (estable)
    - R0 > 1: La enfermedad puede causar una epidemia
    
    Esta clase implementa diferentes metodos para estimar R0 y analizar
    sus implicaciones para la salud publica.
    """
    
    def __init__(self, nombre_enfermedad="Enfermedad infecciosa"):
        """
        Inicializa la calculadora de R0
        
        EXPLICACION:
        ------------
        Configuramos la instancia con el nombre de la enfermedad
        y preparamos las estructuras para almacenar resultados.
        
        Parametros:
        -----------
        nombre_enfermedad : str
            Nombre descriptivo de la enfermedad
        """
        self.nombre = nombre_enfermedad
        self.metodos_calculo = {}
        self.resultados = {}
        
        print(f"CALCULADORA R0 INICIALIZADA PARA: {nombre_enfermedad}")
        print("Listo para estimar el potencial de propagacion")
    
    def calcular_por_tasas(self, beta, gamma):
        """
        Calcula R0 usando las tasas de transmision y recuperacion
        
        EXPLICACION:
        ------------
        Este es el metodo mas basico para calcular R0:
        R0 = β / γ
        
        Donde:
        - β (beta): Tasa de transmision (contactos efectivos por dia)
        - γ (gamma): Tasa de recuperacion (1/duracion_infecciosa)
        
        Este metodo asume:
        1. Poblacion homogeneamente mezclada
        2. Periodo infeccioso constante
        3. No hay intervenciones
        
        Parametros:
        -----------
        beta : float
            Tasa de transmision
        gamma : float
            Tasa de recuperacion
        
        Retorna:
        --------
        float : Valor de R0 calculado
        """
        # VALIDACION: Verificar parametros validos
        if beta < 0:
            raise ValueError("ERROR: Beta (tasa transmision) no puede ser negativa")
        
        if gamma <= 0:
            raise ValueError("ERROR: Gamma (tasa recuperacion) debe ser mayor que 0")
        
        # CALCULO: Formula basica R0 = beta / gamma
        R0 = beta / gamma
        
        # ALMACENAMIENTO: Guardar resultados para analisis posterior
        self.metodos_calculo['por_tasas'] = {
            'beta': beta,
            'gamma': gamma,
            'R0': R0,
            'duracion_infecciosa': 1/gamma
        }
        
        # INTERPRETACION: Mostrar resultados con explicacion
        print(f"\nCALCULO R0 POR TASAS: {self.nombre}")
        print("-" * 50)
        print(f"Beta (tasa transmision): {beta:.3f}")
        print(f"Gamma (tasa recuperacion): {gamma:.3f}")
        print(f"Duracion infecciosa: {1/gamma:.1f} dias")
        print(f"R0 CALCULADO: {R0:.2f}")
        
        self._interpretar_R0(R0)
        
        return R0
    
    def calcular_por_crecimiento_inicial(self, casos_iniciales, tasa_crecimiento, duracion_infecciosa):
        """
        Calcula R0 a partir del crecimiento inicial de casos
        
        EXPLICACION:
        ------------
        Este metodo estima R0 observando como crecen los casos
        al inicio de un brote, cuando casi toda la poblacion es susceptible.
        
        Formula: R0 = 1 + (tasa_crecimiento * duracion_infecciosa)
        
        Donde:
        - tasa_crecimiento: