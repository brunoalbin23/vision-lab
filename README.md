# Vision Lab

Herramienta web para correr inferencia de Computer Vision sobre videos usando modelos YOLO. Subís un video, elegís un modelo, ajustás los parámetros y obtenés el video anotado listo para reproducir o descargar.

![Interfaz de Vision Lab](docs/screenshot.png)


## Requisitos

- Python 3.10+
- ffmpeg 

### Instalar ffmpeg (Windows)

```
winget install ffmpeg
```

Después de instalarlo, abrí una terminal nueva para que tome el PATH actualizado.

### Instalación

```bash
pip install -r requirements.txt
```

## Uso

### Agregar modelos

1. Agrega el modelo (archivo `.pt`) a la carpeta `models/`
2. Opcionalmente, registralo en `models/models.json` para darle nombre y descripción:

```json
{
  "mi_modelo.pt": {
    "name": "Nombre visible en la UI",
    "description": "Descripción del modelo y sus condiciones de uso."
  }
}
```

Si el archivo `.pt` no está en el JSON, la UI usa el nombre del archivo como fallback.

### Ejecutar

```bash
python app.py
```

Abrí el browser en `http://localhost:5000`.

## Parámetros de inferencia

### Confianza (`conf`) — default: 0.40

Umbral mínimo de score para que una detección sea considerada válida. El modelo asigna un score (0 a 1) a cada objeto detectado; solo se muestran los que superan este valor.

| Valor | Efecto |
|-------|--------|
| Bajo (0.1–0.3) | Detecta más cosas, incluyendo detecciones dudosas → Más cajas, Más falsos positivos |
| Alto (0.7–0.9) | Solo muestra lo que el modelo ve con alta certeza → Menos cajas, Puede perder objetos reales |

**Cuándo ajustarlo:**
- Aparecen muchas cajas incorrectas → Subir conf
- Se pierden objetos que deberían detectarse → Bajar conf

---

### Umbral IOU (`iou`) — default: 0.45

Controla la supresión de cajas duplicadas (NMS — Non-Maximum Suppression). Cuando el modelo genera múltiples cajas sobre el mismo objeto, IOU (Intersección sobre Unión) mide cuánto se solapan y decide cuál conservar.

| Valor | Efecto |
|-------|--------|
| Bajo (0.1–0.3) | Elimina duplicados agresivamente → Útil cuando los objetos están bien separados |
| Alto (0.6–0.9) | Tolera más solapamiento antes de eliminar → Evita fusionar objetos muy juntos |

**Cuándo ajustarlo:**
- Aparecen varias cajas sobre el mismo objeto → bajar iou
- Objetos muy juntos se fusionan en una sola caja → subir iou

---

### Referencia rápida

| Problema observado | Acción |
|--------------------|--------|
| Muchos falsos positivos | Subir `conf` |
| Se pierden detecciones | Bajar `conf` |
| Cajas duplicadas sobre el mismo objeto | Bajar `iou` |
| Objetos juntos se fusionan | Subir `iou` |