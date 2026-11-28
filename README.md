# Simulaciones de excitabilidad neuronal

Repositorio con códigos de definición y simulación numérica de modelos matemáticos de excitabilidad neuronal, desarrollados en el contexto de una tesis.

## Contenido del repositorio

### 1. Comparación de modelos FHN

Directorio: `FHN-comparacion/`

- `FHN_comparacion_Definicion.py`: definición del modelo y funciones auxiliares.
- `FHN_comparacion_Simulacion.ipynb`: cuaderno de Jupyter para el análisis y la comparación de los modelos FHN-Basal y FHN-Cortisol.
### 2. Modelo HH-Cortisol

Directorio: `HH-cortisol/`

- `HH_cortisol_Definicion.py`: definición del modelo Hodgkin-Huxley modificado de acuerdo con el planteamiento de Barrett y funciones auxiliares.
- `HH_cortisol_Simulacion.ipynb`: cuaderno de Jupyter para ejecutar las simulaciones y realizar los análisis numéricos correspondientes.
- `imagenes/`: directorio destinado al almacenamiento de las figuras generadas durante las simulaciones.

## Requisitos

Los códigos de este repositorio están desarrollados en Python y utilizan bibliotecas de cómputo científico, análisis numérico y visualización de datos.

Entre las principales bibliotecas utilizadas se encuentran:

- **NumPy:** operaciones numéricas y manejo de arreglos.
- **SciPy:** herramientas de cálculo científico y análisis numérico.
- **Matplotlib:** generación y visualización de gráficas.
- **Pandas:** organización y manipulación de datos.
- **Jupyter Notebook:** ejecución interactiva de los análisis y simulaciones.

Se recomienda utilizar un entorno virtual de Python para instalar y administrar las dependencias de manera independiente.

Algunas representaciones gráficas pueden requerir una instalación externa de LaTeX, dependiendo de la configuración seleccionada en los cuadernos de simulación. Cuando se deshabilita esta opción, Matplotlib utiliza su propio motor de representación matemática (_MathText_).

## Ejecución

Para utilizar los códigos de este repositorio, se recomienda seguir el siguiente procedimiento:

1. Clonar el repositorio en el equipo local:
```
git clone https://github.com/FernandoAcosta10/Simulaciones-FHN-comparacion.git
```
2. Acceder al directorio del proyecto:
``` 
cd Simulaciones-FHN-comparacion
```
3. Instalar las bibliotecas necesarias para ejecutar las simulaciones.
4. Abrir el cuaderno de Jupyter correspondiente al modelo que se desea estudiar.
5. Ejecutar las celdas del cuaderno en orden para reproducir los análisis numéricos y generar las figuras correspondientes.

Los archivos de definición de los modelos contienen las ecuaciones, parámetros y funciones auxiliares utilizadas por los respectivos cuadernos de simulación.

## Reproducibilidad

El objetivo de este repositorio es facilitar la consulta del código y la reproducción de los análisis numéricos presentados en la tesis.

Para favorecer la reproducibilidad, se incluyen los archivos de definición de los modelos y los cuadernos de Jupyter empleados en las simulaciones. Los resultados obtenidos dependen de las ecuaciones, los parámetros, las condiciones iniciales y las configuraciones numéricas especificadas en cada implementación.

Se recomienda conservar las versiones de las bibliotecas utilizadas y las configuraciones de ejecución para facilitar la comparación de resultados.

## Estado del proyecto

Repositorio desarrollado en el contexto de un trabajo de investigación académica. Contiene implementaciones numéricas de modelos de excitabilidad neuronal y sus modificaciones bajo distintas condiciones fisiológicas.
