# Transcriptor local de entrevistas

App local en Python para transcribir videos o audios pesados usando `faster-whisper` y `gradio`.

Todo se procesa localmente en tu computadora. No usa APIs externas, no usa OpenAI API y no sube archivos a internet.

## Instalar dependencias

```bat
pip install -r requirements.txt
```

## Instalar FFmpeg en Windows

```bat
winget install Gyan.FFmpeg
```

Despues de instalar FFmpeg, cierra y vuelve a abrir la terminal si el comando `ffmpeg` no se detecta.

Si Windows muestra que `winget` no se reconoce, puedes instalar FFmpeg manualmente:

1. Descarga FFmpeg para Windows desde https://www.gyan.dev/ffmpeg/builds/
2. Descarga la version `release full`.
3. Descomprime el archivo `.zip`.
4. Copia la carpeta descomprimida a una ruta simple, por ejemplo:

```text
C:\ffmpeg
```

5. Agrega esta carpeta al PATH de Windows:

```text
C:\ffmpeg\bin
```

6. Cierra y vuelve a abrir la terminal.
7. Verifica la instalacion con:

```bat
ffmpeg -version
```

Tambien puedes instalar `winget` instalando o actualizando "App Installer" desde Microsoft Store, pero no es obligatorio si instalas FFmpeg manualmente.

## Ejecutar la app

```bat
python transcriptor_local.py
```

## Ejecutar con el .bat

```bat
run_transcriber.bat
```

La interfaz se abrira en el navegador local.

## Modelos recomendados

- `tiny`: muy rapido, menor precision.
- `base`: rapido, precision aceptable.
- `small`: recomendado para entrevistas en espanol.
- `medium`: mas preciso, pero mas lento.

## Uso con GPU NVIDIA

Como tienes una RTX 4070, se recomienda usar:

- Modo de ejecucion: `GPU NVIDIA`
- Modelo: `small` para equilibrio entre velocidad y precision.
- Modelo: `medium` si el audio tiene ruido o varias personas hablando.
- `compute_type`: `float16`

Cuando seleccionas `GPU NVIDIA`, la app usa:

- `device="cuda"`
- `compute_type="float16"`

La app intenta detectar CUDA/GPU al iniciar. Si no detecta GPU, cambia automaticamente a CPU.

Si aparece un error como `cublas64_12.dll is not found`, instala las librerias NVIDIA para Python:

```bat
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

Despues cierra la app con `Ctrl + C`, abre una nueva terminal y ejecuta otra vez `python transcriptor_local.py`.

## Uso con CPU

- Usa CPU solo si GPU falla.
- CPU es mas compatible, pero mas lento.
- `compute_type`: `int8`

Cuando seleccionas `CPU`, la app usa:

- `device="cpu"`
- `compute_type="int8"`

## Que hacer si falla GPU

- Revisa que los drivers NVIDIA esten instalados y actualizados.
- Revisa CUDA/cuDNN si aparece un error relacionado con CUDA, cuDNN o CTranslate2.
- Prueba temporalmente con modo `CPU` desde la interfaz.
- La app no se cierra si falla GPU; puedes cambiar a CPU y volver a intentar.

## Donde se guardan las transcripciones

Las transcripciones se guardan automaticamente en:

```text
output/
```

La carpeta `output/` se crea automaticamente si no existe.

Cada resultado usa fecha y hora en el nombre para evitar sobrescribir transcripciones anteriores.

## Formatos soportados

- `.mp4`
- `.mov`
- `.mkv`
- `.avi`
- `.mp3`
- `.wav`
- `.m4a`

## Error de FFmpeg

Si aparece un error indicando que falta FFmpeg, instalalo con:

```bat
winget install Gyan.FFmpeg
```

Si no tienes `winget`, usa la instalacion manual descrita arriba. Luego reinicia la terminal y vuelve a ejecutar la app.