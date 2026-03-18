#!/usr/bin/env python3
"""
Generador de datasets epidemiológicos simulados
Para uso educativo en el curso de Python para Epidemiología
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from pathlib import Path

# Configuración
np.random.seed(42)  # Para reproducibilidad
random.seed(42)

# Crear directorio de datos si no existe
DATA_DIR = Path(__file__).parent
DATA_DIR.mkdir(exist_ok=True)

def generar_datos_pacientes(n_pacientes=1000):
    """
    Genera dataset de pacientes simulados con datos epidemiológicos
    """
    print(f"Generando dataset de {n_pacientes} pacientes...")
    
    # Listas para datos
    datos = []
    
    # Enfermedades bajo vigilancia
    enfermedades = ['Dengue', 'COVID-19', 'Influenza', 'Chikungunya', 'Zika', 'Malaria', 'Tuberculosis']
    
    # Regiones de salud
    regiones = ['Metropolitana', 'Norte', 'Sur', 'Este', 'Oeste', 'Central']
    
    # Hospitales/centros de salud
    establecimientos = [
        'Hospital Regional', 'Hospital General', 'Centro de Salud Urbano',
        'Centro de Salud Rural', 'Puesto de Salud', 'Clínica Privada'
    ]
    
    # Síntomas comunes
    sintomas_comunes = [
        'Fiebre', 'Cefalea', 'Mialgia', 'Artralgia', 'Tos',
        'Dificultad respiratoria', 'Dolor torácico', 'Náuseas',
        'Vómitos', 'Diarrea', 'Erupción cutánea', 'Conjuntivitis'
    ]
    
    # Generar pacientes
    for i in range(n_pacientes):
        # Datos demográficos
        edad = np.random.randint(0, 100)
        sexo = random.choice(['M', 'F'])
        
        # Fechas
        fecha_sintomas = datetime(2024, 1, 1) + timedelta(days=np.random.randint(0, 365))
        fecha_notificacion = fecha_sintomas + timedelta(days=np.random.randint(0, 7))
        fecha_diagnostico = fecha_notificacion + timedelta(days=np.random.randint(0, 3))
        
        # Enfermedad (distribución no uniforme)
        if random.random() < 0.3:
            enfermedad = 'Dengue'
        elif random.random() < 0.5:
            enfermedad = 'COVID-19'
        elif random.random() < 0.7:
            enfermedad = 'Influenza'
        else:
            enfermedad = random.choice(enfermedades)
        
        # Síntomas (1-6 síntomas por paciente)
        n_sintomas = np.random.randint(1, 7)
        sintomas_paciente = random.sample(sintomas_comunes, n_sintomas)
        
        # Signos vitales
        temperatura = round(np.random.normal(37.0, 1.0), 1)
        if enfermedad == 'Dengue':
            temperatura = min(41.0, temperatura + np.random.uniform(0.5, 2.0))
        
        frecuencia_cardiaca = np.random.randint(60, 120)
        presion_sistolica = np.random.randint(100, 160)
        presion_diastolica = np.random.randint(60, 100)
        saturacion_oxigeno = np.random.randint(90, 100)
        
        # Resultados de laboratorio
        tiene_prueba = random.random() < 0.8
        if tiene_prueba:
            resultado_prueba = random.choice(['Positivo', 'Negativo', 'Indeterminado'])
            if enfermedad in ['Dengue', 'COVID-19']:
                resultado_prueba = 'Positivo' if random.random() < 0.7 else 'Negativo'
        else:
            resultado_prueba = 'No realizado'
        
        # Desenlace
        if random.random() < 0.95:
            desenlace = 'Recuperado'
            fecha_alta = fecha_diagnostico + timedelta(days=np.random.randint(3, 14))
        elif random.random() < 0.98:
            desenlace = 'Hospitalizado'
            fecha_alta = fecha_diagnostico + timedelta(days=np.random.randint(7, 21))
        else:
            desenlace = 'Fallecido'
            fecha_alta = fecha_diagnostico + timedelta(days=np.random.randint(1, 10))
        
        # Factores de riesgo
        factores_riesgo = []
        if random.random() < 0.3:
            factores_riesgo.append('Diabetes')
        if random.random() < 0.25:
            factores_riesgo.append('Hipertensión')
        if random.random() < 0.2:
            factores_riesgo.append('Obesidad')
        if random.random() < 0.15:
            factores_riesgo.append('Enfermedad cardiovascular')
        if edad > 60 and random.random() < 0.4:
            factores_riesgo.append('Adulto mayor')
        
        # Crear registro
        paciente = {
            'id_paciente': f'P{str(i+1).zfill(4)}',
            'edad': edad,
            'sexo': sexo,
            'region': random.choice(regiones),
            'establecimiento': random.choice(establecimientos),
            'enfermedad': enfermedad,
            'fecha_sintomas': fecha_sintomas.date(),
            'fecha_notificacion': fecha_notificacion.date(),
            'fecha_diagnostico': fecha_diagnostico.date(),
            'sintomas': ';'.join(sintomas_paciente),
            'temperatura': temperatura,
            'frecuencia_cardiaca': frecuencia_cardiaca,
            'presion_sistolica': presion_sistolica,
            'presion_diastolica': presion_diastolica,
            'saturacion_oxigeno': saturacion_oxigeno,
            'prueba_realizada': tiene_prueba,
            'resultado_prueba': resultado_prueba,
            'desenlace': desenlace,
            'fecha_alta': fecha_alta.date() if desenlace != 'Fallecido' else '',
            'factores_riesgo': ';'.join(factores_riesgo) if factores_riesgo else 'Ninguno',
            'vacunado_covid': random.random() < 0.7,
            'viaje_reciente': random.random() < 0.2,
            'contacto_caso': random.random() < 0.3
        }
        
        datos.append(paciente)
    
    # Crear DataFrame
    df = pd.DataFrame(datos)
    
    # Guardar como CSV
    csv_path = DATA_DIR / 'pacientes_epidemiologia.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8')
    
    print(f"Dataset de pacientes guardado en: {csv_path}")
    print(f"Forma: {df.shape}")
    
    return df

def generar_datos_vigilancia_diaria():
    """
    Genera dataset de vigilancia diaria por enfermedad y región
    """
    print("Generando dataset de vigilancia diaria...")
    
    # Fechas (último año)
    fecha_inicio = datetime(2024, 1, 1)
    fecha_fin = datetime(2024, 12, 31)
    fechas = pd.date_range(start=fecha_inicio, end=fecha_fin, freq='D')
    
    # Enfermedades
    enfermedades = ['Dengue', 'COVID-19', 'Influenza', 'Chikungunya', 'Zika']
    
    # Regiones
    regiones = ['Metropolitana', 'Norte', 'Sur', 'Este', 'Oeste', 'Central']
    
    # Poblaciones por región (en miles)
    poblaciones = {
        'Metropolitana': 3500,
        'Norte': 1200,
        'Sur': 900,
        'Este': 1100,
        'Oeste': 800,
        'Central': 1300
    }
    
    datos = []
    
    for fecha in fechas:
        for region in regiones:
            for enfermedad in enfermedades:
                # Patrones estacionales
                dia_del_año = fecha.timetuple().tm_yday
                
                if enfermedad == 'Dengue':
                    # Estacionalidad: pico en verano
                    base = 50 + 40 * np.sin(2 * np.pi * (dia_del_año - 100) / 365)
                    # Variación regional
                    factor_region = {
                        'Metropolitana': 1.5,
                        'Norte': 1.8,
                        'Sur': 1.2,
                        'Este': 1.6,
                        'Oeste': 1.0,
                        'Central': 1.3
                    }
                    casos = int(max(0, np.random.poisson(base * factor_region[region])))
                    
                elif enfermedad == 'COVID-19':
                    # Patrón más constante con brotes ocasionales
                    base = 30 + 20 * np.cos(2 * np.pi * dia_del_año / 180)
                    # Brote aleatorio
                    if random.random() < 0.05:
                        base *= np.random.uniform(2, 4)
                    casos = int(max(0, np.random.poisson(base)))
                    
                elif enfermedad == 'Influenza':
                    # Estacionalidad invernal
                    base = 40 + 30 * np.sin(2 * np.pi * (dia_del_año - 270) / 365)
                    casos = int(max(0, np.random.poisson(base)))
                    
                else:
                    # Enfermedades menos frecuentes
                    base = 5 + 3 * np.random.rand()
                    casos = int(max(0, np.random.poisson(base)))
                
                # Hospitalizaciones (proporción de casos)
                tasa_hospitalizacion = {
                    'Dengue': 0.05,
                    'COVID-19': 0.10,
                    'Influenza': 0.03,
                    'Chikungunya': 0.02,
                    'Zika': 0.01
                }
                hospitalizaciones = int(casos * tasa_hospitalizacion[enfermedad] * np.random.uniform(0.8, 1.2))
                
                # Defunciones (raro)
                tasa_mortalidad = {
                    'Dengue': 0.001,
                    'COVID-19': 0.005,
                    'Influenza': 0.0005,
                    'Chikungunya': 0.0001,
                    'Zika': 0.00005
                }
                defunciones = int(casos * tasa_mortalidad[enfermedad] * np.random.uniform(0.5, 1.5))
                defunciones = min(defunciones, casos)  # No más defunciones que casos
                
                # Crear registro
                registro = {
                    'fecha': fecha.date(),
                    'region': region,
                    'enfermedad': enfermedad,
                    'casos': casos,
                    'hospitalizaciones': hospitalizaciones,
                    'defunciones': defunciones,
                    'poblacion': poblaciones[region] * 1000  # Convertir a número absoluto
                }
                
                datos.append(registro)
    
    # Crear DataFrame
    df = pd.DataFrame(datos)
    
    # Calcular tasas
    df['tasa_incidencia'] = (df['casos'] / df['poblacion']) * 100000
    df['tasa_hospitalizacion'] = (df['hospitalizaciones'] / df['casos'].replace(0, 1)) * 100
    df['tasa_mortalidad'] = (df['defunciones'] / df['casos'].replace(0, 1)) * 100
    
    # Guardar como CSV
    csv_path = DATA_DIR / 'vigilancia_diaria.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8')
    
    # También guardar versión resumida por semana
    df['fecha'] = pd.to_datetime(df['fecha'])
    df['semana_epidemiologica'] = df['fecha'].dt.isocalendar().week
    df['año'] = df['fecha'].dt.year
    
    df_semanal = df.groupby(['año', 'semana_epidemiologica', 'region', 'enfermedad']).agg({
        'casos': 'sum',
        'hospitalizaciones': 'sum',
        'defunciones': 'sum',
        'poblacion': 'first',
        'tasa_incidencia': 'mean'
    }).reset_index()
    
    csv_semanal_path = DATA_DIR / 'vigilancia_semanal.csv'
    df_semanal.to_csv(csv_semanal_path, index=False, encoding='utf-8')
    
    print(f"Dataset diario guardado en: {csv_path}")
    print(f"Dataset semanal guardado en: {csv_semanal_path}")
    print(f"Forma diario: {df.shape}, Forma semanal: {df_semanal.shape}")
    
    return df, df_semanal

def generar_datos_encuesta_salud(n_encuestados=500):
    """
    Genera dataset de encuesta de salud poblacional
    """
    print(f"Generando dataset de encuesta de salud ({n_encuestados} encuestados)...")
    
    datos = []
    
    # Regiones
    regiones = ['Metropolitana', 'Norte', 'Sur', 'Este', 'Oeste', 'Central']
    
    # Niveles educativos
    niveles_educativos = [
        'Sin educación', 'Primaria', 'Secundaria',
        'Técnico', 'Universitario', 'Posgrado'
    ]
    
    # Ocupaciones
    ocupaciones = [
        'Estudiante', 'Empleado público', 'Empleado privado',
        'Trabajador independiente', 'Ama de casa', 'Jubilado',
        'Desempleado', 'Agricultor'
    ]
    
    # Condiciones crónicas
    condiciones_cronicas = [
        'Hipertensión', 'Diabetes', 'Asma', 'EPOC',
        'Enfermedad cardiovascular', 'Obesidad', 'Artritis',
        'Cáncer', 'Enfermedad renal', 'Depresión'
    ]
    
    # Hábitos de vida
    habitos = ['Fumador', 'Consumo alcohol', 'Sedentario', 'Dieta no saludable']
    
    for i in range(n_encuestados):
        # Datos demográficos
        edad = np.random.randint(18, 85)
        sexo = random.choice(['M', 'F'])
        region = random.choice(regiones)
        
        # Socioeconómicos
        nivel_educativo = random.choice(niveles_educativos)
        ocupacion = random.choice(ocupaciones)
        
        # Ingreso mensual aproximado (en unidades locales)
        if nivel_educativo in ['Universitario', 'Posgrado']:
            ingreso = np.random.randint(30000, 100000)
        elif nivel_educativo == 'Técnico':
            ingreso = np.random.randint(20000, 50000)
        elif nivel_educativo == 'Secundaria':
            ingreso = np.random.randint(15000, 30000)
        else:
            ingreso = np.random.randint(8000, 20000)
        
        # Condiciones de salud
        n_condiciones = np.random.poisson(0.5)  # Promedio 0.5 condiciones por persona
        condiciones = random.sample(condiciones_cronicas, min(n_condiciones, len(condiciones_cronicas)))
        
        # Hábitos (cada uno con probabilidad independiente)
        habitos_persona = []
        for habito in habitos:
            if random.random() < 0.3:  # 30% probabilidad por hábito
                habitos_persona.append(habito)
        
        # Vacunación
        vacunado_covid = random.random() < 0.7
        vacunado_influenza = random.random() < 0.5
        vacunado_otras = random.random() < 0.6
        
        # Acceso a servicios de salud
        tiene_seguro = random.random() < 0.8
        ultima_consulta = np.random.randint(0, 24)  # Meses desde última consulta
        
        # Calidad de vida (escala 1-10)
        calidad_vida = np.random.randint(4, 10)
        
        # Crear registro
        encuestado = {
            'id_encuestado': f'E{str(i+1).zfill(4)}',
            'edad': edad,
            'sexo': sexo,
            'region': region,
            'nivel_educativo': nivel_educativo,
            'ocupacion': ocupacion,
            'ingreso_mensual': ingreso,
            'condiciones_cronicas': ';'.join(condiciones) if condiciones else 'Ninguna',
            'habitos': ';'.join(habitos_persona) if habitos_persona else 'Ninguno',
            'vacunado_covid': vacunado_covid,
            'vacunado_influenza': vacunado_influenza,
            'vacunado_otras': vacunado_otras,
            'tiene_seguro_salud': tiene_seguro,
            'meses_ultima_consulta': ultima_consulta,
            'calidad_vida': calidad_vida,
            'satisfaccion_salud': np.random.randint(3, 10)
        }
        
        datos.append(encuestado)
    
    # Crear DataFrame
    df = pd.DataFrame(datos)
    
    # Guardar como CSV
    csv_path = DATA_DIR / 'encuesta_salud.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8')
    
    print(f"Dataset de encuesta guardado en: {csv_path}")
    print(f"Forma: {df.shape}")
    
    return df

def generar_datos_laboratorio(n_muestras=2000):
    """
    Genera dataset de resultados de laboratorio
    """
    print(f"Generando dataset de laboratorio ({n_muestras} muestras)...")
    
    datos = []
    
    # Tipos de prueba
    pruebas = [
        'PCR Dengue', 'NS1 Dengue', 'IgM Dengue',
        'PCR COVID-19', 'Antígeno COVID-19',
        'PCR Influenza', 'Cultivo Influenza',
        'Serología Chikungunya', 'PCR Zika',
        'Frotis Malaria', 'PCR Tuberculosis'
    ]
    
    # Métodos
    metodos = ['PCR', 'ELISA', 'RDT', 'Cultivo', 'Microscopía', 'Serología']
    
    # Laboratorios
    laboratorios = [
        'Laboratorio Nacional', 'Laboratorio Regional',
        'Laboratorio Hospitalario', 'Laboratorio Privado'
    ]
    
    for i in range(n_muestras):
        # Información de la muestra
        tipo_prueba = random.choice(pruebas)
        metodo = random.choice(metodos)
        laboratorio = random.choice(laboratorios)
        
        # Fechas
        fecha_toma = datetime(2024, 1, 1) + timedelta(days=np.random.randint(0, 365))
        fecha_recepcion = fecha_toma + timedelta(days=np.random.randint(0, 3))
        fecha_resultado = fecha_recepcion + timedelta(days=np.random.randint(1, 5))
        
        # Resultado
        if 'Dengue' in tipo_prueba:
            resultado = random.choice(['Positivo', 'Negativo', 'Indeterminado'])
            # Mayor probabilidad de positivo para Dengue
            if random.random() < 0.4:
                resultado = 'Positivo'
        elif 'COVID' in tipo_prueba:
            resultado = random.choice(['Positivo', 'Negativo'])
        else:
            resultado = random.choice(['Positivo', 'Negativo', 'No concluyente'])
        
        # Valores cuantitativos (si aplica)
        if resultado == 'Positivo' and 'PCR' in metodo:
            ct_value = round(np.random.uniform(15, 35), 1)
        else:
            ct_value = ''
        
        # Calidad de la muestra
        calidad = random.choice(['Adecuada', 'Inadecuada', 'Hemolizada', 'Insuficiente'])
        
        # Tiempo de procesamiento
        tiempo_procesamiento = (fecha_resultado - fecha_recepcion).days
        
        # Crear registro
        muestra = {
            'id_muestra': f'M{str(i+1).zfill(5)}',
            'tipo_prueba': tipo_prueba,
            'metodo': metodo,
            'laboratorio': laboratorio,
            'fecha_toma': fecha_toma.date(),
            'fecha_recepcion': fecha_recepcion.date(),
            'fecha_resultado': fecha_resultado.date(),
            'resultado': resultado,
            'ct_value': ct_value,
            'calidad_muestra': calidad,
            'tiempo_procesamiento_dias': tiempo_procesamiento,
            'validado': random.random() < 0.9
        }
        
        datos.append(muestra)
    
    # Crear DataFrame
    df = pd.DataFrame(datos)
    
    # Guardar como CSV
    csv_path = DATA_DIR / 'laboratorio.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8')
    
    print(f"Dataset de laboratorio guardado en: {csv_path}")
    print(f"Forma: {df.shape}")
    
    return df

def generar_datos_txt():
    """
    Genera archivos TXT con datos epidemiológicos en formato legible
    """
    print("Generando archivos TXT...")
    
    # 1. Archivo con definiciones de variables
    definiciones = """VARIABLES EPIDEMIOLÓGICAS - DEFINICIONES

ID_PACIENTE: Identificador único del paciente
EDAD: Edad en años al momento del diagnóstico
SEXO: Sexo biológico (M: Masculino, F: Femenino)
REGION: Región de salud donde reside el paciente
ENFERMEDAD: Enfermedad notificada según clasificación CIE-10
FECHA_SINTOMAS: Fecha de inicio de síntomas (YYYY-MM-DD)
FECHA_NOTIFICACION: Fecha de notificación al sistema de vigilancia
FECHA_DIAGNOSTICO: Fecha de confirmación diagnóstica
SINTOMAS: Lista de síntomas presentes, separados por punto y coma
TEMPERATURA: Temperatura corporal en grados Celsius
FRECUENCIA_CARDIACA: Latidos por minuto
PRESION_SISTOLICA: Presión arterial sistólica (mmHg)
PRESION_DIASTOLICA: Presión arterial diastólica (mmHg)
SATURACION_OXIGENO: Saturación de oxígeno en porcentaje
PRUEBA_REALIZADA: Indica si se realizó prueba diagnóstica
RESULTADO_PRUEBA: Resultado de la prueba diagnóstica
DESENLACE: Evolución del caso (Recuperado/Hospitalizado/Fallecido)
FECHA_ALTA: Fecha de alta médica o defunción
FACTORES_RIESGO: Factores de riesgo asociados, separados por punto y coma
VACUNADO_COVID: Indica si el paciente estaba vacunado contra COVID-19
VIAJE_RECIENTE: Indica si hubo viaje reciente a zona endémica
CONTACTO_CASO: Indica si hubo contacto con caso confirmado

NOTAS:
- Los valores faltantes se representan con cadena vacía
- Fechas en formato ISO 8601 (YYYY-MM-DD)
- Temperaturas > 38°C indican fiebre
- Saturación < 92% indica hipoxia
- Toda información es simulada para fines educativos
"""
    
    txt_path = DATA_DIR / 'definiciones_variables.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(definiciones)
    
    # 2. Archivo con umbrales epidemiológicos
    umbrales = """UMBRALES EPIDEMIOLÓGICOS PARA VIGILANCIA

TASA DE INCIDENCIA:
  Baja: < 10 por 100,000 habitantes
  Moderada: 10-50 por 100,000 habitantes
  Alta: > 50 por 100,000 habitantes
  Muy alta: > 100 por 100,000 habitantes

TASA DE HOSPITALIZACIÓN:
  Normal: < 5% de los casos
  Elevada: 5-10% de los casos
  Muy elevada: > 10% de los casos

TASA DE MORTALIDAD:
  Baja: < 1% de los casos
  Moderada: 1-5% de los casos
  Alta: > 5% de los casos

ALERTAS POR CRECIMIENTO SEMANAL:
  Vigilancia: > 20% de crecimiento
  Alerta: > 50% de crecimiento
  Brote: > 100% de crecimiento por 2 semanas consecutivas

UMBRALES CLÍNICOS:
  Fiebre: Temperatura > 38.0°C
  Fiebre alta: Temperatura > 39.5°C
  Hipotermia: Temperatura < 35.0°C
  Taquicardia: Frecuencia cardíaca > 100 lpm
  Bradicardia: Frecuencia cardíaca < 60 lpm
  Hipotensión: Presión sistólica < 90 mmHg
  Hipertensión: Presión sistólica > 140 mmHg
  Hipoxia: Saturación de oxígeno < 92%
  Hipoxia severa: Saturación de oxígeno < 85%

DEFINICIÓN DE BROTE:
  1. Aumento significativo en el número de casos respecto al esperado
  2. Agregación temporal y espacial de casos
  3. Identificación de fuente común o mecanismo de transmisión
  4. Impacto en servicios de salud

CRITERIOS DE NOTIFICACIÓN URGENTE:
  - Enfermedades con potencial epidémico
  - Casos con desenlace fatal
  - Brotes en instituciones cerradas
  - Eventos de importancia internacional
"""
    
    txt_path = DATA_DIR / 'umbrales_epidemiologicos.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(umbrales)
    
    # 3. Archivo con ejemplo de datos en formato plano
    ejemplo = """EJEMPLO DE DATOS EPIDEMIOLÓGICOS - FORMATO PLANO

ID|EDAD|SEXO|REGION|ENFERMEDAD|FECHA_SINTOMAS|CASOS|HOSPITALIZACIONES|DEFUNCIONES
P0001|32|M|Metropolitana|Dengue|2024-03-15|1|0|0
P0002|45|F|Norte|COVID-19|2024-03-14|1|1|0
P0003|28|M|Sur|Influenza|2024-03-13|1|0|0
P0004|67|F|Este|Dengue|2024-03-12|1|1|0
P0005|53|M|Oeste|Chikungunya|2024-03-11|1|0|0
P0006|19|F|Central|Zika|2024-03-10|1|0|0
P0007|41|M|Metropolitana|COVID-19|2024-03-09|1|0|0
P0008|36|F|Norte|Dengue|2024-03-08|1|0|0
P0009|29|M|Sur|Influenza|2024-03-07|1|0|0
P0010|58|F|Este|Malaria|2024-03-06|1|1|0

NOTAS:
- Separador: pipe (|)
- Codificación: UTF-8
- Fechas: YYYY-MM-DD
- Valores numéricos sin separadores de miles
- Valores faltantes: campo vacío
"""
    
    txt_path = DATA_DIR / 'ejemplo_formato_plano.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(ejemplo)
    
    print(f"Archivos TXT generados en: {DATA_DIR}")
    
    return True

def main():
    """Función principal para generar todos los datasets"""
    print("=" * 70)
    print("GENERADOR DE DATASETS EPIDEMIOLÓGICOS SIMULADOS")
    print("Para uso educativo en el curso de Python para Epidemiología")
    print("=" * 70)
    
    # Generar todos los datasets
    df_pacientes = generar_datos_pacientes(1000)
    df_vigilancia, df_semanal = generar_datos_vigilancia_diaria()
    df_encuesta = generar_datos_encuesta_salud(500)
    df_laboratorio = generar_datos_laboratorio(2000)
    generar_datos_txt()
    
    # Generar archivo README
    readme = f"""# DATASETS EPIDEMIOLÓGICOS SIMULADOS

## Descripción
Estos datasets han sido generados para fines educativos en el curso de Python para Epidemiología.
Contienen datos simulados que representan escenarios realistas de vigilancia en salud pública.

## Archivos generados

### 1. pacientes_epidemiologia.csv
- **Descripción**: Datos individuales de pacientes con enfermedades bajo vigilancia
- **Registros**: {len(df_pacientes):,}
- **Columnas**: {len(df_pacientes.columns)}
- **Período**: Enero a Diciembre 2024
- **Variables**: Datos demográficos, clínicos, epidemiológicos y de desenlace

### 2. vigilancia_diaria.csv
- **Descripción**: Datos agregados diarios por enfermedad y región
- **Registros**: {len(df_vigilancia):,}
- **Período**: Todo el año 2024 (365 días)
- **Variables**: Casos, hospitalizaciones, defunciones, tasas calculadas

### 3. vigilancia_semanal.csv
- **Descripción**: Datos agregados semanales (resumen de vigilancia_diaria)
- **Registros**: {len(df_semanal):,}
- **Variables**: Totales semanales por enfermedad y región

### 4. encuesta_salud.csv
- **Descripción**: Datos de encuesta de salud poblacional
- **Registros**: {len(df_encuesta):,}
- **Variables**: Socioeconómicas, condiciones crónicas, hábitos, vacunación

### 5. laboratorio.csv
- **Descripción**: Resultados de pruebas de laboratorio
- **Registros**: {len(df_laboratorio):,}
- **Variables**: Tipo de prueba, método, resultados, tiempos de procesamiento

### 6. Archivos TXT
- **definiciones_variables.txt**: Definiciones de variables epidemiológicas
- **umbrales_epidemiologicos.txt**: Umbrales para vigilancia y alertas
- **ejemplo_formato_plano.txt**: Ejemplo de datos en formato plano

## Uso educativo
Estos datasets están diseñados para:
1. Práctica de limpieza y validación de datos
2. Análisis exploratorio de datos en salud
3. Cálculo de indicadores epidemiológicos
4. Visualización de datos de salud pública
5. Desarrollo de sistemas de vigilancia

## Notas importantes
- Todos los datos son **simulados** y no representan información real
- Los patrones epidemiológicos (estacionalidad, distribución) son aproximaciones
- Diseñado específicamente para ejercicios de programación en Python
- Incluye errores y valores faltantes intencionales para práctica de limpieza

## Requisitos
- Python 3.8+
- Pandas
- NumPy

## Generación
Para regenerar los datasets:
```bash
python generar_datasets.py
```

---
Generado el: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    readme_path = DATA_DIR / 'README.md'
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme)
    
    print("\n" + "=" * 70)
    print("GENERACIÓN COMPLETADA EXITOSAMENTE")
    print("=" * 70)
    print(f"Total datasets generados: 5 CSV + 3 TXT + 1 README")
    print(f"Ubicación: {DATA_DIR}")
    print("\nArchivos generados:")
    for archivo in DATA_DIR.glob('*'):
        if archivo.is_file():
            tamaño = archivo.stat().st_size
            print(f"  • {archivo.name} ({tamaño:,} bytes)")
    
    print("\n¡Listo para usar en los ejercicios del curso!")

if __name__ == "__main__":
    main()