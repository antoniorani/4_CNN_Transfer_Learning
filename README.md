# Vision AI Lab

Autor: Antonio Ramos Nieto. Curso de IA y Estadística de Datos.

Laboratorio estático de CNN y transfer learning: gatos y perros, InceptionV3 congelada, Global Average Pooling, entrenamiento real del clasificador binario en TensorFlow.js y predicción de imágenes propias.

## Publicación manual (solo docente)

La web admite dos formatos. Elige uno, no hace falta subir ambos. Confirma los derechos de redistribución de las fotografías y la atribución de los pesos antes de publicar en este repositorio público.

### Opción A: ZIP original (GitHub Desktop)

Descomprime el ZIP original `vision_ai_lab_assets.zip`. Clona este repositorio con GitHub Desktop, copia el contenido de su carpeta `assets` a la carpeta `assets` del repositorio, conservando las subcarpetas `features`, `images`, `model`, `verification` y los ficheros `manifest.json`, `checksums.json`, `README.txt`. Haz Commit to main y Push origin. No subas el ZIP entero. No necesita tokens ni notebooks. El fichero train.f32 (49.152.000 bytes) supera el límite de subida por navegador, por eso se usa Desktop.

### Opción B: recursos agrupados (subida por navegador)

Descomprime los paquetes pequeños preparados a partir del ZIP original. Copia los 54 archivos resultantes directamente a `assets/`, sin subcarpetas extra. En GitHub, Add file → Upload files → Commit changes. Deben existir `assets/catalog.json`, los pares de archivos .f32/.zip, `assets/model.json` y sus 21 shards, los archivos de verificación y origen.txt.

### GitHub Pages

Settings → Pages → Deploy from a branch → main → / (root) → Save.

URL: https://antoniorani.github.io/4_CNN_Transfer_Learning/

La aplicación carga automáticamente los recursos publicados. Los alumnos no tienen que descargar ni cargar archivos de datos. Solo pueden seleccionar opcionalmente una fotografía propia en el paso 6.

## Diseño

El paso 4 explica ImageNet, InceptionV3 y transfer learning, representa la base congelada, el promedio global y el clasificador entrenable, y permite explorar las dimensiones reales de los 11 módulos Inception para la entrada de 150 × 150. La configuración y la visualización de la red densa aparecen agrupadas en el mismo color morado de su bloque en la ilustración general, con un enlace directo desde el esquema. Al final se muestra el recuento dinámico de parámetros entrenables, congelados y totales (21.802.784 parámetros de la base original de Keras).

Recorrido: explorar imágenes, preparar datos, experimentar con convoluciones y pooling, diseñar la red, entrenar y evaluar. El número de originales se selecciona entre 100 y 2.000 en incrementos de 100 para mantener ambas clases equilibradas.

- 2.000 originales de entrenamiento, dos variantes por original, 500 validación, 500 test.
- Las muestras de entrenamiento se eligen de forma equilibrada; en el formato agrupado solo se descargan los bloques de características necesarios; en el original se carga el conjunto correspondiente. Las variantes pertenecen únicamente a entrenamiento.
- Características reales de 2.048 dimensiones, float32 little-endian. Gato=0, perro=1.
- Cada alumno entrena una nueva cabeza densa (Adam, 0,001, lotes de 32, entropía cruzada binaria). No se entrena InceptionV3.
- La inferencia con fotos del conjunto de test utiliza las características precalculadas; para fotos nuevas se carga el GraphModel original de InceptionV3 (unos 87 MB) bajo demanda. Entrada RGB 150×150, 0–255; el modelo incorpora la normalización.
- Los filtros de demostración de convolución son kernels didácticos, no filtros aprendidos por InceptionV3.
- TensorFlow.js y JSZip se cargan desde jsDelivr. Se recomienda navegador actualizado y probar el recorrido antes de clase.

## Fuentes

Dataset: https://download.mlcc.google.com/mledu-datasets/cats_and_dogs_filtered.zip
Pesos: Keras InceptionV3 / ImageNet.
