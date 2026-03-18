# Modulo 3: Analisis Exploratorio de Datos en Epidemiologia

## Objetivo del Modulo
Desarrollar habilidades para explorar, limpiar y visualizar datos epidemiologicos complejos, identificando patrones, anomalias y relaciones que fundamenten analisis epidemiologicos avanzados.

---

## 3.1 Fundamentos del Analisis Exploratorio de Datos (EDA) en Epidemiologia

### Importancia del EDA en Salud Publica

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

print("ANALISIS EXPLORATORIO DE DATOS EN EPIDEMIOLOGIA")
print("=" * 70)

# EXPLICACION: Importamos las librerias esenciales para EDA en epidemiologia
# - pandas: Para manipulacion y exploracion de datos tabulares
# - numpy: Para calculos numericos y estadisticos
# - matplotlib y seaborn: Para visualizacion de datos
# - scipy.stats: Para pruebas estadisticas avanzadas
# - warnings: Para suprimir advertencias no criticas

# Configuracion de visualizacion
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("Librerias cargadas correctamente para analisis exploratorio")
print("Listo para explorar y visualizar datos epidemiologicos")
```

---

## 🧹 3.2 Limpieza y Preprocesamiento de Datos Epidemiológicos

### Sistema de Calidad de Datos en Salud
```python
class SistemaCalidadDatosEpidemiologicos:
    """
    Sistema completo para evaluacion y mejora de calidad de datos epidemiologicos
    
    EXPLICACION:
    ------------
    En epidemiologia, la calidad de los datos es fundamental porque:
    1. Decisiones de salud publica se basan en estos datos
    2. Modelos predictivos requieren datos confiables
    3. Publicaciones cientificas exigen datos de alta calidad
    
    Esta clase implementa estandares internacionales de calidad de datos en salud,
    evaluando 5 dimensiones clave definidas por la OMS:
    
    1. COMPLETITUD: Todos los datos necesarios estan presentes
    2. EXACTITUD: Los datos son correctos y precisos
    3. CONSISTENCIA: Los datos no se contradicen entre si
    4. VALIDEZ: Los datos cumplen con reglas y formatos definidos
    5. OPORTUNIDAD: Los datos estan disponibles cuando se necesitan
    
    Cada dimension se evalua y se genera un reporte con recomendaciones
    para mejorar la calidad de los datos epidemiologicos.
    """
    
    def __init__(self, datos):
        """
        Inicializa el sistema de calidad de datos
        
        EXPLICACION:
        ------------
        Creamos una copia de los datos para no modificar el original
        y preparamos las estructuras para almacenar resultados.
        
        Parametros:
        -----------
        datos : pandas.DataFrame
            Dataset epidemiologico a evaluar
        """
        self.datos = datos.copy()  # Trabajar con copia para no alterar original
        self.reporte_calidad = {}  # Almacenara resultados de evaluacion
        self.problemas_detectados = []  # Lista de problemas encontrados
        self.datos_limpios = None  # Version limpia de los datos
        
        print("Sistema de Calidad de Datos Epidemiologicos inicializado")
        print(f"Dataset recibido: {len(datos)} registros, {len(datos.columns)} variables")
        
    def evaluar_calidad_completa(self):
        """
        Evalua la calidad de datos en multiples dimensiones
        
        EXPLICACION:
        ------------
        Este metodo ejecuta una evaluacion completa de calidad siguiendo
        el marco de la Organizacion Mundial de la Salud (OMS) para
        sistemas de informacion en salud.
        
        Proceso:
        1. Evaluar cada dimension por separado
        2. Calcular puntuacion total
        3. Generar recomendaciones especificas
        4. Producir reporte ejecutivo
        
        Retorna:
        --------
        dict : Reporte completo de calidad con puntuaciones y recomendaciones
        """
        print("\nEVALUACION DE CALIDAD DE DATOS EPIDEMIOLOGICOS")
        print("=" * 60)
        print("OBJETIVO: Identificar problemas y recomendar mejoras")
        print("BASADO EN: Estandares OMS para calidad de datos en salud")
        print("-" * 60)
        
        # INICIALIZACION: Estructura para el reporte
        self.reporte_calidad = {
            'dimensiones': {},      # Resultados por dimension
            'puntuacion_total': 0,  # Puntuacion global (0-100)
            'recomendaciones': []   # Acciones recomendadas
        }
        
        print("\nEVALUANDO LAS 5 DIMENSIONES DE CALIDAD:")
        print("-" * 40)
        
        # 1. COMPLETITUD: ¿Todos los datos necesarios estan presentes?
        print("1. Evaluando COMPLETITUD...")
        completitud = self._evaluar_completitud()
        self.reporte_calidad['dimensiones']['completitud'] = completitud
        
        # 2. EXACTITUD: ¿Los datos son correctos y precisos?
        print("2. Evaluando EXACTITUD...")
        exactitud = self._evaluar_exactitud()
        self.reporte_calidad['dimensiones']['exactitud'] = exactitud
        
        # 3. CONSISTENCIA: ¿Los datos no se contradicen?
        print("3. Evaluando CONSISTENCIA...")
        consistencia = self._evaluar_consistencia()
        self.reporte_calidad['dimensiones']['consistencia'] = consistencia
        
        # 4. VALIDEZ: ¿Los datos cumplen con reglas definidas?
        print("4. Evaluando VALIDEZ...")
        validez = self._evaluar_validez()
        self.reporte_calidad['dimensiones']['validez'] = validez
        
        # 5. OPORTUNIDAD: ¿Los datos estan disponibles a tiempo?
        print("5. Evaluando OPORTUNIDAD...")
        oportunidad = self._evaluar_oportunidad()
        self.reporte_calidad['dimensiones']['oportunidad'] = oportunidad
        
        # CALCULO: Puntuacion total (promedio ponderado)
        print("\nCALCULANDO PUNTUACION TOTAL...")
        self._calcular_puntuacion_total()
        
        # RECOMENDACIONES: Acciones para mejorar la calidad
        print("GENERANDO RECOMENDACIONES...")
        self._generar_recomendaciones()
        
        # REPORTE: Mostrar resultados finales
        self._mostrar_reporte_final()
        
        return self.reporte_calidad
    
    def _evaluar_completitud(self):
        """
        Evalua la completitud de los datos epidemiologicos
        
        EXPLICACION:
        ------------
        La completitud mide que tan completo esta un conjunto de datos.
        En epidemiologia, datos incompletos pueden llevar a:
        - Subestimacion de casos
        - Sesgos en el analisis
        - Conclusiones incorrectas
        
        Metodologia:
        1. Calculamos porcentaje general de valores faltantes
        2. Identificamos columnas criticas (variables esenciales)
        3. Evaluamos completitud especifica en columnas criticas
        4. Asignamos puntuacion basada en umbrales epidemiologicos
        
        Columnas criticas tipicas en epidemiologia:
        - edad: Fundamental para analisis por grupos de edad
        - enfermedad: Esencial para vigilancia especifica
        - fecha_sintomas: Necesaria para series temporales
        - sexo: Importante para analisis por genero
        
        Retorna:
        --------
        dict : Resultados de evaluacion de completitud
        """
        print("  • Calculando completitud general...")
        
        # CALCULO 1: Completitud general del dataset
        # EXPLICACION: Porcentaje de celdas con valores vs vacias
        total_celdas = self.datos.size
        celdas_vacias = self.datos.isnull().sum().sum()
        porcentaje_vacios = (celdas_vacias / total_celdas) * 100
        
        print(f"    - Celdas totales: {total_celdas}")
        print(f"    - Celdas vacias: {celdas_vacias} ({porcentaje_vacios:.1f}%)")
        
        # IDENTIFICACION: Columnas criticas para epidemiologia
        # EXPLICACION: Algunas variables son mas importantes que otras
        columnas_criticas = ['edad', 'enfermedad', 'fecha_sintomas', 'sexo']
        columnas_presentes = [col for col in columnas_criticas if col in self.datos.columns]
        
        print(f"  • Identificando columnas criticas...")
        print(f"    - Columnas criticas definidas: {columnas_criticas}")
        print(f"    - Columnas presentes en datos: {columnas_presentes}")
        
        # CALCULO 2: Completitud en columnas criticas
        # EXPLICACION: La completitud en variables clave es mas importante
        if columnas_presentes:
            vacios_criticos = self.datos[columnas_presentes].isnull().sum().sum()
            total_criticos = len(self.datos) * len(columnas_presentes)
            porcentaje_vacios_criticos = (vacios_criticos / total_criticos) * 100
            
            print(f"  • Evaluando completitud en columnas criticas...")
            print(f"    - Celdas criticas totales: {total_criticos}")
            print(f"    - Celdas criticas vacias: {vacios_criticos}")
            print(f"    - Porcentaje vacios criticos: {porcentaje_vacios_criticos:.1f}%")
        else:
            porcentaje_vacios_criticos = 100
            print(f"  ⚠️  ADVERTENCIA: Ninguna columna critica encontrada en los datos")
        
        # PUNTUACION: Asignar puntuacion basada en umbrales
        # EXPLICACION: Usamos umbrales basados en estandares de calidad
        # de sistemas de informacion en salud
        
        print(f"  • Asignando puntuacion de completitud...")
        
        if porcentaje_vacios_criticos == 0:
            puntuacion = 100
            nivel = "EXCELENTE"
            print(f"    - Puntuacion: {puntuacion} ({nivel}) - Datos completos")
        elif porcentaje_vacios_criticos < 5:
            puntuacion = 80
            nivel = "BUENO"
            print(f"    - Puntuacion: {puntuacion} ({nivel}) - Menos del 5% vacios")
        elif porcentaje_vacios_criticos < 15:
            puntuacion = 60
            nivel = "ACEPTABLE"
            print(f"    - Puntuacion: {puntuacion} ({nivel}) - Menos del 15% vacios")
        elif porcentaje_vacios_criticos < 30:
            puntuacion = 40
            nivel = "DEFICIENTE"
            print(f"    - Puntuacion: {puntuacion} ({nivel}) - Menos del 30% vacios")
        else:
            puntuacion = 20
            nivel = "INACEPTABLE"
            print(f"    - Puntuacion: {puntuacion} ({nivel}) - Mas del 30% vacios")
        
        # RESULTADOS: Compilar metricas
        return {
            'puntuacion': puntuacion,
            'nivel': nivel,
            'metricas': {
                'porcentaje_vacios_total': porcentaje_vacios,
                'porcentaje_vacios_criticos': porcentaje_vacios_criticos,
                'columnas_criticas_evaluadas': columnas_presentes
            }
        }
    
    def _evaluar_exactitud(self):
        """Evalúa la exactitud de los datos"""
        problemas_exactitud = []
        
        # 1. Verificar rangos de edad válidos
        if 'edad' in self.datos.columns:
            edades_invalidas = self.datos[
                (self.datos['edad'] < 0) | (self.datos['edad'] > 120)
            ]
            if len(edades_invalidas) > 0:
                problemas_exactitud.append({
                    'tipo': 'EDAD_INVALIDA',
                    'descripcion': f'Edades fuera de rango (0-120): {len(edades_invalidas)} casos',
                    'ejemplos': edades_invalidas['edad'].unique()[:5].tolist()
                })
        
        # 2. Verificar fechas coherentes
        if all(col in self.datos.columns for col in ['fecha_sintomas', 'fecha_diagnostico']):
            fechas_incoherentes = self.datos[
                pd.to_datetime(self.datos['fecha_diagnostico']) < pd.to_datetime(self.datos['fecha_sintomas'])
            ]
            if len(fechas_incoherentes) > 0:
                problemas_exactitud.append({
                    'tipo': 'FECHAS_INCOHERENTES',
                    'descripcion': f'Diagnóstico antes de síntomas: {len(fechas_incoherentes)} casos'
                })
        
        # 3. Verificar valores categóricos válidos
        if 'sexo' in self.datos.columns:
            valores_sexo = self.datos['sexo'].unique()
            valores_validos = ['M', 'F']
            valores_invalidos = [v for v in valores_sexo if v not in valores_validos]
            
            if valores_invalidos:
                problemas_exactitud.append({
                    'tipo': 'SEXO_INVALIDO',
                    'descripcion': f'Valores de sexo inválidos: {valores_invalidos}'
                })
        
        # Calcular puntuación basada en problemas encontrados
        total_registros = len(self.datos)
        problemas_graves = sum(1 for p in problemas_exactitud if p['tipo'] in ['EDAD_INVALIDA', 'FECHAS_INCOHERENTES'])
        
        if problemas_graves == 0:
            puntuacion = 90
            nivel = "EXCELENTE"
        elif problemas_graves / total_registros < 0.01:
            puntuacion = 70
            nivel = "BUENO"
        elif problemas_graves / total_registros < 0.05:
            puntuacion = 50
            nivel = "ACEPTABLE"
        else:
            puntuacion = 30
            nivel = "DEFICIENTE"
        
        return {
            'puntuacion': puntuacion,
            'nivel': nivel,
            'problemas': problemas_exactitud,
            'total_problemas': len(problemas_exactitud)
        }
    
    def _evaluar_consistencia(self):
        """Evalúa la consistencia interna de los datos"""
        problemas_consistencia = []
        
        # 1. Consistencia entre edad y categorías relacionadas
        if all(col in self.datos.columns for col in ['edad', 'hospitalizado', 'resultado']):
            # Pacientes muy jóvenes hospitalizados por enfermedades leves
            inconsistentes = self.datos[
                (self.datos['edad'] < 5) & 
                (self.datos['hospitalizado'] == True) & 
                (self.datos['resultado'] == 'Fallecido')
            ]
            if len(inconsistentes) > 0:
                problemas_consistencia.append({
                    'tipo': 'CONSISTENCIA_EDAD_HOSPITAL',
                    'descripcion': f'Niños <5 años hospitalizados y fallecidos: {len(inconsistentes)} casos',
                    'revision_necesaria': 'ALTA'
                })
        
        # 2. Consistencia temporal
        if 'dias_sintomas' in self.datos.columns:
            # Síntomas por tiempo improbablemente largo
            sintomas_largos = self.datos[self.datos['dias_sintomas'] > 90]
            if len(sintomas_largos) > 0:
                problemas_consistencia.append({
                    'tipo': 'TIEMPO_SINTOMAS_IMPROBABLE',
                    'descripcion': f'Síntomas >90 días: {len(sintomas_largos)} casos',
                    'revision_necesaria': 'MEDIA'
                })
        
        # Calcular puntuación
        if len(problemas_consistencia) == 0:
            puntuacion = 95
            nivel = "EXCELENTE"
        elif len(problemas_consistencia) <= 2:
            puntuacion = 75
            nivel = "BUENO"
        elif len(problemas_consistencia) <= 5:
            puntuacion = 55
            nivel = "ACEPTABLE"
        else:
            puntuacion = 35
            nivel = "DEFICIENTE"
        
        return {
            'puntuacion': puntuacion,
            'nivel': nivel,
            'problemas': problemas_consistencia
        }
    
    def _evaluar_validez(self):
        """Evalúa la validez epidemiológica de los datos"""
        problemas_validez = []
        
        # 1. Distribución de edades por enfermedad
        if 'edad' in self.datos.columns and 'enfermedad' in self.datos.columns:
            for enfermedad in self.datos['enfermedad'].unique():
                edades = self.datos[self.datos['enfermedad'] == enfermedad]['edad']
                
                # Verificar distribución plausible
                if len(edades) >= 10:
                    # Calcular percentiles
                    p5, p95 = np.percentile(edades, [5, 95])
                    
                    # Para ciertas enfermedades, rangos de edad esperados
                    if enfermedad == 'Dengue' and p5 > 40:
                        problemas_validez.append({
                            'tipo': 'DISTRIBUCION_EDAD_INUSUAL',
                            'descripcion': f'Dengue con percentil 5 de edad >40: {p5:.1f} años',
                            'enfermedad': enfermedad
                        })
        
        # 2. Tasas de hospitalización por enfermedad
        if all(col in self.datos.columns for col in ['enfermedad', 'hospitalizado']):
            tasas_hospitalizacion = self.datos.groupby('enfermedad')['hospitalizado'].mean()
            
            for enfermedad, tasa in tasas_hospitalizacion.items():
                # Tasas esperadas por enfermedad (valores de referencia)
                tasas_esperadas = {
                    'Dengue': 0.05,      # 5%
                    'COVID-19': 0.15,    # 15%
                    'Influenza': 0.03,   # 3%
                    'Chikungunya': 0.02, # 2%
                    'Zika': 0.01,        # 1%
                    'Malaria': 0.10      # 10%
                }
                
                if enfermedad in tasas_esperadas:
                    esperada = tasas_esperadas[enfermedad]
                    if abs(tasa - esperada) > esperada * 0.5:  # 50% de diferencia
                        problemas_validez.append({
                            'tipo': 'TASA_HOSPITALIZACION_ATIPICA',
                            'descripcion': f'{enfermedad}: tasa {tasa:.3f} vs esperada {esperada:.3f}',
                            'diferencia': abs(tasa - esperada) / esperada
                        })
        
        # Calcular puntuación
        if len(problemas_validez) == 0:
            puntuacion = 90
            nivel = "EXCELENTE"
        elif len(problemas_validez) <= 3:
            puntuacion = 70
            nivel = "BUENO"
        elif len(problemas_validez) <= 6:
            puntuacion = 50
            nivel = "ACEPTABLE"
        else:
            puntuacion = 30
            nivel = "DEFICIENTE"
        
        return {
            'puntuacion': puntuacion,
            'nivel': nivel,
            'problemas': problemas_validez
        }
    
    def _evaluar_oportunidad(self):
        """Evalúa la oportunidad (timeliness) de los datos"""
        if 'fecha_sintomas' in self.datos.columns and 'fecha_diagnostico' in self.datos.columns:
            # Calcular retraso diagnóstico
            self.datos['fecha_sintomas_dt'] = pd.to_datetime(self.datos['fecha_sintomas'])
            self.datos['fecha_diagnostico_dt'] = pd.to_datetime(self.datos['fecha_diagnostico'])
            self.datos['retraso_diagnostico'] = (self.datos['fecha_diagnostico_dt'] - self.datos['fecha_sintomas_dt']).dt.days
            
            retraso_promedio = self.datos['retraso_diagnostico'].mean()
            retraso_mediano = self.datos['retraso_diagnostico'].median()
            
            # Evaluar según estándares epidemiológicos
            if retraso_mediano <= 2:
                puntuacion = 95
                nivel = "EXCELENTE"
                evaluacion = "Diagnóstico oportuno"
            elif retraso_mediano <= 5:
                puntuacion = 75
                nivel = "BUENO"
                evaluacion = "Diagnóstico aceptable"
            elif retraso_mediano <= 10:
                puntuacion = 55
                nivel = "ACEPTABLE"
                evaluacion = "Diagnóstico tardío"
            else:
                puntuacion = 35
                nivel = "DEFICIENTE"
                evaluacion = "Diagnóstico muy tardío"
            
            return {
                'puntuacion': puntuacion,
                'nivel': nivel,
                'evaluacion': evaluacion,
                'metricas': {
                    'retraso_promedio_dias': retraso_promedio,
                    'retraso_mediano_dias': retraso_mediano,
                    'casos_con_retraso_extremo': (self.datos['retraso_diagnostico'] > 30).sum()
                }
            }
        else:
            return {
                'puntuacion': 0,
                'nivel': "NO EVALUABLE",
                'evaluacion': "Faltan fechas para evaluación"
            }
    
    def _calcular_puntuacion_total(self):
        """Calcula puntuación total de calidad"""
        dimensiones = self.reporte_calidad['dimensiones']
        
        # Pesos según importancia en epidemiología
        pesos = {
            'completitud': 0.25,
            'exactitud': 0.30,
            'consistencia': 0.20,
            'validez': 0.15,
            'oportunidad': 0.10
        }
        
        puntuacion_total = 0
        for dim, info in dimensiones.items():
            if dim in pesos and 'puntuacion' in info:
                puntuacion_total += info['puntuacion'] * pesos[dim]
        
        self.reporte_calidad['puntuacion_total'] = puntuacion_total
        
        # Clasificación general
        if puntuacion_total >= 90:
            clasificacion = "EXCELENTE"
        elif puntuacion_total >= 75:
            clasificacion = "BUENO"
        elif puntuacion_total >= 60:
            clasificacion = "ACEPTABLE"
        elif puntuacion_total >= 40:
            clasificacion = "DEFICIENTE"
        else:
            clasificacion = "INACEPTABLE"
        
        self.reporte_calidad['clasificacion_general'] = clasificacion
    
    def _generar_recomendaciones(self):
        """Genera recomendaciones basadas en los hallazgos"""
        recomendaciones = []
        dimensiones = self.reporte_calidad['dimensiones']
        
        # Recomendaciones por dimensión
        for dim, info in dimensiones.items():
            if info['nivel'] in ['DEFICIENTE', 'INACEPTABLE']:
                if dim == 'completitud':
                    recomendaciones.append("🔴 PRIORIT