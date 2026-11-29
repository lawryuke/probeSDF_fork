# Plan de implementación de video a malla 3D

## Resultado y alcance

Una persona graba un objeto rígido desde Android o PC, sube el video y recibe un modelo que puede girar en un visor React. Durante la reconstrucción puede ver una primera superficie y observar cómo gana detalle. El servicio entrega una malla PLY de máxima resolución y una versión GLB con color por vértice para el visor. La escala se presenta como relativa salvo que la captura incluya una medida conocida. Las caras que permanecen ocultas durante toda la grabación quedan fuera de la cobertura verificable.

El primer despliegue propuesto es una aplicación web React, un servidor Linux y un proceso de reconstrucción en la RTX 4060 ya probada. La prueba DTU 63 confirma el tramo desde escena calibrada hasta malla. La implementación local incluye captura web, calibración, revisión de máscaras, conversión de escena y entrega al visor. El recorrido de software se prueba con un video formado a partir de DTU. La evaluación física con teléfonos y objetos propios queda para el piloto. [Arranque y uso del estudio](../capture/README.md) Para ofrecer un servicio comercial hay que resolver los derechos de uso del motor o elegir otro con licencia adecuada. [Licencia de ProbeSDF](../LICENSE.md)

## Experiencia de grabación

| Decisión | Valor inicial del piloto |
|---|---|
| Objeto y entorno | Objeto inmóvil con textura visible, luz difusa y fondo fijo. Empezar con una zapatilla. Registrar vidrio, espejos y objetos deformables como casos difíciles. |
| Recorrido | Unos 60 s. Una vuelta a media altura y otra elevada unos 30–45°, siempre apuntando al objeto. La cámara se desplaza alrededor de él. En PC, permitir subir el video de un teléfono cuando la webcam sea fija. |
| Imagen | Cámara trasera principal a 1×, 1080p y 30 fps como preferencia. Mantener la orientación, el objeto completo y aproximadamente dos tercios del encuadre ocupados. Bloquear enfoque y exposición si el dispositivo lo permite. |
| Interfaz | Vista en vivo, temporizador, instrucciones de la vuelta actual y reproducción antes de enviar. Indicar si un cuadro sale borroso solo cuando exista una medición. Al terminar, ofrecer repetir o subir el original. |
| Formato | Negociar un formato admitido por el navegador y aceptar archivos MP4, MOV o WebM que el servidor pueda decodificar. Solicitar cámara al iniciar la captura sobre HTTPS y prescindir del audio. Si se rechaza el permiso, ofrecer selección de archivo. |

Son parámetros iniciales de producto. Ajustarlos con videos propios según desenfoque, tasa de registro y calidad de la malla. Durante la grabación, el temporizador describe el recorrido solicitado. La comprobación geométrica de cobertura llega después de estimar las cámaras. [Guía de captura fotogramétrica](https://developer.apple.com/documentation/realitykit/capturing-photographs-for-realitykit-object-capture/)

## Arquitectura

| Componente | Responsabilidad |
|---|---|
| Cliente React | Grabar o importar video, reanudar la subida, mostrar el estado y dibujar la última malla disponible con Three.js. Mantener la cámara del visor al sustituir la geometría. |
| API y almacenamiento | Asignar un identificador de trabajo, comprobar que pertenece al usuario y almacenar por separado videos, resultados y metadatos. Conservar etapa, intento activo y último resultado publicado para recuperar la sesión. |
| Cola y proceso de reconstrucción | Ejecutar FFmpeg, COLMAP, segmentación, conversión y ProbeSDF en orden. Empezar con un trabajo de reconstrucción por GPU. Medir uso máximo de RAM y VRAM antes de aumentar concurrencia. |
| Publicación | Validar cada malla terminada, producir un GLB apto para el dispositivo y enviar al cliente un evento con su URL. Los archivos viajan por HTTP y los avances por eventos de servidor (SSE). |

## Etapas de procesamiento y controles

| Etapa | Operación y salida | Control antes de continuar |
|---|---|---|
| 1. Recibir el video | Completar la subida en un área privada. Inspeccionar con ffprobe la pista de video, duración, resolución, rotación y tamaño real. Registrar la huella del archivo y la versión del perfil de proceso. | Verificar que la pista se puede decodificar. Aplicar límites de duración, bytes y píxeles definidos para el despliegue. Informar si hay que volver a subir o volver a grabar. |
| 2. Elegir vistas | Aplicar una sola orientación y extraer inicialmente 2 cuadros por segundo, unos 120 por minuto. Conservar nombre, tiempo original y dimensiones en un manifiesto. Descartar duplicados y cuadros borrosos sin perder segmentos completos del recorrido. | Revisar muestras de las dos vueltas. Si un tramo queda vacío, buscar cuadros alternativos en el original. |
| 3. Estimar cámaras | Ejecutar extracción de características, correspondencias y reconstrucción dispersa en COLMAP. Empezar con emparejamiento secuencial y probar exhaustivo si quedan componentes separados. Producir poses, intrínsecos y nube dispersa. | Registrar vistas aceptadas frente a seleccionadas, error de reproyección y distribución de cámaras. Verificar que el modelo elegido cubra el objeto por ambos lados y a ambas alturas. Un porcentaje alto concentrado en una sola cara es insuficiente. |
| 4. Rectificar y segmentar | Ejecutar la rectificación de COLMAP, conservar su modelo actualizado y generar máscaras binarias en esas mismas imágenes. Para el prototipo se admiten máscaras revisadas a mano. Para el producto, inicializar la segmentación del objeto y propagarla entre vistas con opción de corrección. | Ver superposiciones de las máscaras con las fotos. Confirmar bordes, huecos y objetos finos. Rechazar máscaras vacías y resolver nombres o dimensiones incompatibles. |
| 5. Preparar la escena | Convertir las vistas registradas en los cuatro archivos nativos de ProbeSDF. Generar una caja de reconstrucción centrada en el objeto y guardar la transformación de coordenadas. | Proyectar puntos 3D conocidos sobre varias imágenes y comparar con sus observaciones y máscaras. Confirmar la caja desde varios ángulos antes de reservar la GPU. |
| 6. Reconstruir | Ejecutar Headless para el instante 0, con exportación de mallas activada. Guardar salida de consola, nivel de detalle y tiempos. Exportar renders para revisión y activar el volumen si se necesita para pasos posteriores. | Comprobar el retorno del proceso y validar que la malla esperada contiene vértices finitos, caras y referencias a vértices válidos. |
| 7. Publicar | Conservar el PLY original. Simplificar las versiones para el visor según peso y fluidez, conservar el color por vértice y convertir a GLB. Mantener origen, orientación y escala entre niveles. | Abrir el GLB con el mismo visor de Android y PC. Comparar silueta y color con imágenes de entrada. Publicar la versión final después de validar el archivo completo. |

### Conversión de COLMAP a ProbeSDF

Implementar un conversor independiente del script DTU. El contrato de entrada es el modelo disperso rectificado, las fotos rectificadas y una máscara por vista registrada. Relacionar cada imagen por nombre y cada calibración mediante su identificador de cámara de COLMAP. Asignar un identificador consecutivo de ProbeSDF a cada **vista**, incluso cuando varias compartan la misma lente. Conservar esa correspondencia en el manifiesto. [Formato de COLMAP](https://colmap.github.io/format.html) · [Especificación local de ProbeSDF](../scripts/Schedule.py)

| Archivo | Contenido que debe generar el conversor |
|---|---|
| `calib.xml` | Ancho, alto e intrínsecos rectificados de cada vista. Convertir su cuaternión a rotación y usar la transformación mundo a cámara. Con imágenes rectificadas, los coeficientes de distorsión son cero. |
| `sequence.xml` | Un elemento por vista con el mismo ID que en la calibración, su foto y su máscara. Usar rutas relativas a la escena para poder moverla. El video representa un objeto estático y por ello los campos `beginId` y `endId` valen cero. |
| `sceneconfig.txt` | Rutas a calibración, secuencia, programa de optimización y destino. Configurar las cámaras activas según el número real de vistas, las máscaras, la caja y la exportación de mallas. |
| `schedule.json` | Usar como punto de partida los niveles de detalle de la prueba DTU. Versionar el perfil y evaluar sus parámetros sobre capturas propias. |

Para estimar la caja, seleccionar puntos dispersos cuyas proyecciones caigan dentro de las máscaras en varias vistas y descartar puntos aislados. Si quedan muy pocos puntos del objeto, permitir ajustar la caja con las vistas calibradas. Si se normalizan las coordenadas, aplicar la misma transformación al objeto y a las poses, y guardar su inversa para la exportación. Probar que un punto proyecte al mismo píxel antes y después de normalizar. Una medida física conocida permite fijar la escala si la aplicación necesita centímetros.

Ejemplo de invocación del motor sobre una escena ya generada. El proceso necesita acceso a `params.txt` y `resources/shaders` desde su directorio de trabajo. En el servicio, preparar un directorio por intento con parámetros controlados y los recursos del motor. Las rutas de exportación y cachés escribibles deben quedar aisladas.

```bash
# Desde la raíz de ProbeSDF para una prueba manual
./Release/Headless /ruta/al/trabajo/escena/sceneconfig.txt 0 0
```

La malla de mayor resolución se espera en `<destino>/LOD0/mesh_0.ply`. La app puede presentar una vista sólida y permitir al usuario activar la visualización de los triángulos sobre la misma geometría. Un GLB con color por vértice entrega una apariencia estática; conservar el volumen aprendido si también se requiere el renderizado dependiente de la dirección de vista. [Entrada del ejecutable](../src/HeadlessMain.cpp) · [Exportación de resultados](../src/sequence/Sequence.cpp)

## Vistas previas, progreso y recuperación

En la prueba local de las frutas, LOD4 ocupó 576 KiB, LOD2 unos 9,7 MiB y LOD0 unos 154 MiB en PLY. Probar primero LOD4 y LOD2 como vistas progresivas, y probar el GLB final en un Android de referencia antes de fijar el presupuesto de triángulos. El cliente mantiene la versión visible mientras carga la siguiente y libera la anterior después del cambio. La nube dispersa de COLMAP puede servir como vista de diagnóstico de cobertura.

Headless emite nivel y progreso con retornos de carro. El adaptador debe reconocerlos y comunicar etapa y nivel, evitando calcular una ETA a partir del porcentaje sin mediciones. ProbeSDF delega la escritura del PLY a una tarea asíncrona. Instrumentar el fin de esa escritura, validar el PLY, cerrar el GLB temporal y publicarlo con una clave versionada antes de emitir el evento de vista previa. La mera aparición de un nombre de archivo no acredita una exportación completa.

| Contrato propuesto | Comportamiento |
|---|---|
| `POST /jobs` | Crear el trabajo y devolver ID e instrucciones de subida reanudable. |
| `POST /jobs/{id}/submit` | Verificar el archivo completo y encolar una sola vez aunque el cliente reintente. |
| `GET /jobs/{id}` | Devolver etapa actual, última vista previa, resultado final y, ante un fallo, causa legible y acción disponible. |
| `GET /jobs/{id}/events` | Emitir eventos SSE de etapa, avance, vista previa, finalización o error con ID creciente. Al reconectar, recuperar eventos pendientes o consultar el estado actual. |
| `GET /jobs/{id}/artifacts/{version}` | Servir un resultado ya publicado, con acceso limitado al propietario y al periodo de conservación acordado. |

Mantener estados persistentes para subida, cola, preparación, calibración, segmentación, reconstrucción, publicación y finalización. Distinguir un fallo técnico reintentable de una captura que necesita otra vuelta. Si la GPU se queda sin memoria, registrar el nivel y el perfil y reintentar con un perfil de menor resolución identificado en el resultado. Usar directorios separados por intento y permitir publicar solo al intento vigente. Reanudar desde la última etapa completa cuyos insumos y parámetros sigan teniendo la misma huella. Definir con el producto los periodos de conservación del original, máscaras, reconstrucción y descargas, y ofrecer borrado del trabajo.

## Orden de implementación y aceptación

| Entrega | Prueba de aceptación |
|---|---|
| 1. Visor con resultados existentes | Servir las frutas ya exportadas. Abrir LOD4, rotar, recibir LOD2 y conservar el punto de vista en Android y PC. Medir tiempo hasta la primera vista y fluidez al girar. |
| 2. Proceso local desde un video propio | Grabar una zapatilla y ejecutar la cadena completa primero con máscaras revisadas. Reproducir la ejecución a partir del manifiesto, validar las proyecciones y abrir el PLY y GLB resultantes. Revisar la forma desde varias vistas, incluyendo alguna reservada para evaluación si hay cobertura suficiente. |
| 3. Servicio y avances reales | Ejecutar la captura anterior como trabajo en cola. Mostrar una malla validada mientras el mismo trabajo sigue refinándose, cerrar el navegador, volver y recuperar el estado y el resultado. |
| 4. Captura React de extremo a extremo | Grabar desde Android e importar desde PC. Probar video vertical, subida interrumpida, cámara sin permiso y video movido o con una sola cara visible. El usuario debe poder recuperar la subida o entender qué necesita volver a grabar. |
| 5. Piloto con distintos objetos | Medir tasa de trabajos que producen malla aceptable, pérdida de vistas, fallos de máscaras, tiempo hasta primera malla, tiempo total, máximos de RAM y VRAM y peso del GLB. Fijar umbrales con esas mediciones y documentar dispositivos y condiciones de prueba. |

El piloto queda validado cuando un usuario puede grabar un objeto propio, recibir una vista previa manipulable durante el cálculo y descargar una malla que conserva la forma observada. La prueba de las frutas sirve como control de regresión del motor y del visor. La grabación propia valida las partes nuevas del sistema.
