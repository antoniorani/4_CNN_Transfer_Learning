# Vision AI Lab · Práctica 04

Autor: Antonio Ramos Nieto. Curso de IA y Estadística de Datos.

Laboratorio estático de CNN y transfer learning: gatos y perros, InceptionV3 congelada, Global Average Pooling, entrenamiento real del clasificador binario en TensorFlow.js y predicción de imágenes propias.

## Publicación

1. Descomprime el paquete **vision_ai_lab_github_assets.zip** generado a partir de los recursos del docente.
2. En [assets](./assets), usa Add file → Upload files y arrastra todos los archivos descomprimidos directamente dentro de esa carpeta (no subas el ZIP grande). No cambies nombres. El catálogo, las características, las fotos y los 21 shards deben quedar juntos.
3. Antes de publicar, confirma que dispones de derechos para redistribuir las fotografías y revisa la atribución de los pesos de InceptionV3. Consulta assets/origen.txt.
4. Settings → Pages → Deploy from a branch → main → / (root).

URL prevista: https://antoniorani.github.io/4_CNN_Transfer_Learning/

La publicación de los recursos es una operación única del docente. Los alumnos no necesitan descargar, descomprimir ni seleccionar ningún archivo de datos: la web los carga automáticamente desde GitHub Pages según los necesita. La única selección de archivo que aparece en la práctica es la fotografía propia opcional del paso 6.

## Diseño

- 2.000 originales de entrenamiento, dos variantes por original, 500 validación, 500 test.
- Las muestras de entrenamiento se eligen de forma equilibrada; solo se descargan los bloques de características necesarios. Las variantes pertenecen únicamente a entrenamiento.
- Características reales de 2.048 dimensiones, float32 little-endian. Gato=0, perro=1.
- Cada alumno entrena una nueva cabeza densa (Adam, 0,001, lotes de 32, entropía cruzada binaria). No se entrena InceptionV3.
- La inferencia con fotos del conjunto de test utiliza las características precalculadas; para fotos nuevas se carga el GraphModel original de InceptionV3 (unos 87 MB) bajo demanda. Entrada RGB 150×150, 0–255; el modelo incorpora la normalización.
- Los filtros de demostración de convolución son kernels didácticos, no filtros aprendidos por InceptionV3.
- TensorFlow.js y JSZip se cargan desde jsDelivr. Se recomienda navegador actualizado y probar el recorrido antes de clase.

## Fuentes

Dataset: https://download.mlcc.google.com/mledu-datasets/cats_and_dogs_filtered.zip
Pesos: Keras InceptionV3 / ImageNet.
