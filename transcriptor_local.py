from __future__ import annotations

import datetime as dt
import os
import shutil
import site
import traceback
from pathlib import Path
from typing import Iterable

import gradio as gr


APP_TITLE = "Transcriptor local de entrevistas"
OUTPUT_DIR = Path("output")
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".mp3", ".wav", ".m4a"}
COMMON_FFMPEG_PATHS = [
    Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
    Path(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"),
    Path.home() / r"scoop\shims\ffmpeg.exe",
]


def configure_nvidia_dll_paths() -> list[str]:
    """
    Agrega al proceso las carpetas donde pip instala DLLs de NVIDIA.

    En Windows, paquetes como nvidia-cublas-cu12 y nvidia-cudnn-cu12 pueden
    quedar instalados en site-packages, pero esas carpetas no siempre estan en
    la ruta de busqueda de DLLs. Esto evita errores como cublas64_12.dll no
    encontrado despues de instalar las dependencias con pip.
    """
    candidate_roots: list[Path] = []

    try:
        candidate_roots.extend(Path(path) for path in site.getsitepackages())
    except Exception:
        pass

    try:
        candidate_roots.append(Path(site.getusersitepackages()))
    except Exception:
        pass

    dll_dirs: list[str] = []
    relative_dirs = [
        Path("nvidia") / "cublas" / "bin",
        Path("nvidia") / "cudnn" / "bin",
        Path("nvidia") / "cuda_nvrtc" / "bin",
    ]

    for root in candidate_roots:
        for relative_dir in relative_dirs:
            dll_dir = root / relative_dir
            if dll_dir.exists():
                dll_dir_str = str(dll_dir)
                dll_dirs.append(dll_dir_str)
                os.environ["PATH"] = dll_dir_str + os.pathsep + os.environ.get("PATH", "")
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(dll_dir_str)
                    except OSError:
                        pass

    return dll_dirs


NVIDIA_DLL_DIRS = configure_nvidia_dll_paths()

from faster_whisper import WhisperModel


def format_seconds(seconds: float) -> str:
    """Convierte segundos a formato HH:MM:SS."""
    total_seconds = int(seconds or 0)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def find_ffmpeg() -> str | None:
    """
    Busca FFmpeg en PATH y en rutas comunes de Windows.

    Si lo encuentra fuera del PATH, agrega su carpeta al PATH de este proceso
    para que las librerias de audio/video tambien puedan localizarlo.
    """
    ffmpeg_from_path = shutil.which("ffmpeg")
    if ffmpeg_from_path:
        return ffmpeg_from_path

    for candidate in COMMON_FFMPEG_PATHS:
        if candidate.exists():
            ffmpeg_dir = str(candidate.parent)
            os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
            return str(candidate)

    return None


def check_ffmpeg() -> bool:
    """Verifica si FFmpeg esta disponible."""
    return find_ffmpeg() is not None


def detect_cuda_gpu() -> tuple[bool, str]:
    """
    Detecta CUDA/GPU NVIDIA de forma conservadora.

    faster-whisper usa CTranslate2. La verificacion exacta ocurre al cargar el
    modelo, pero estas comprobaciones permiten informar al usuario antes.
    """
    try:
        import ctranslate2

        cuda_count = ctranslate2.get_cuda_device_count()
        if cuda_count > 0:
            return True, f"GPU NVIDIA/CUDA disponible ({cuda_count} dispositivo(s))."
        return False, "No se detecto GPU CUDA disponible. Se usara CPU automaticamente."
    except Exception:
        pass

    if shutil.which("nvidia-smi"):
        return True, "nvidia-smi detectado. CUDA se validara al cargar el modelo."

    return False, "No se detecto GPU CUDA disponible. Se usara CPU automaticamente."


def validate_input_file(file_path: str | None, manual_file_path: str | None = None) -> Path:
    """Valida que el archivo exista y tenga una extension permitida."""
    if manual_file_path and manual_file_path.strip():
        file_path = manual_file_path.strip().strip('"')

    if not file_path:
        raise ValueError("Debes subir un archivo de audio/video o pegar su ruta local.")

    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise ValueError("El archivo seleccionado no existe o no se puede leer.")

    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(f"Formato no valido. Usa uno de estos formatos: {allowed}.")

    return path


def build_markdown(
    source_name: str,
    model_name: str,
    language: str,
    execution_mode: str,
    created_at: str,
    clean_text: str,
    timestamped_text: str,
) -> str:
    """Construye el contenido Markdown solicitado."""
    return f"""# Transcripción de entrevista

## Información
- Archivo: {source_name}
- Modelo utilizado: {model_name}
- Idioma: {language}
- Modo de ejecución: {execution_mode}
- Fecha de transcripción: {created_at}

## Transcripción limpia

{clean_text}

## Transcripción con timestamps

{timestamped_text}
"""


def build_plain_text(
    source_name: str,
    model_name: str,
    language: str,
    execution_mode: str,
    created_at: str,
    clean_text: str,
    timestamped_text: str,
) -> str:
    """Construye el contenido TXT equivalente al Markdown."""
    return f"""Transcripción de entrevista

Información
Archivo: {source_name}
Modelo utilizado: {model_name}
Idioma: {language}
Modo de ejecución: {execution_mode}
Fecha de transcripción: {created_at}

Transcripción limpia

{clean_text}

Transcripción con timestamps

{timestamped_text}
"""


def save_outputs(
    source_path: Path,
    model_name: str,
    language: str,
    execution_mode: str,
    clean_text: str,
    timestamped_text: str,
) -> tuple[str, str, str]:
    """Guarda archivos .md y .txt en output/ con fecha y hora."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    now = dt.datetime.now()
    created_at = now.strftime("%Y-%m-%d %H:%M:%S")
    timestamp = now.strftime("%Y%m%d_%H%M%S")
    safe_stem = "".join(
        char if char.isalnum() or char in ("-", "_") else "_"
        for char in source_path.stem
    ).strip("_") or "transcripcion"

    base_name = f"{timestamp}_{safe_stem}"
    md_path = OUTPUT_DIR / f"{base_name}.md"
    txt_path = OUTPUT_DIR / f"{base_name}.txt"

    md_content = build_markdown(
        source_path.name,
        model_name,
        language,
        execution_mode,
        created_at,
        clean_text,
        timestamped_text,
    )
    txt_content = build_plain_text(
        source_path.name,
        model_name,
        language,
        execution_mode,
        created_at,
        clean_text,
        timestamped_text,
    )

    md_path.write_text(md_content, encoding="utf-8")
    txt_path.write_text(txt_content, encoding="utf-8")

    return str(md_path), str(txt_path), created_at


def transcribe_segments(segments: Iterable) -> tuple[str, str]:
    """Separa la salida del modelo en texto limpio y texto con timestamps."""
    clean_parts: list[str] = []
    timestamped_lines: list[str] = []

    for segment in segments:
        text = (segment.text or "").strip()
        if not text:
            continue

        clean_parts.append(text)
        start = format_seconds(segment.start)
        end = format_seconds(segment.end)
        timestamped_lines.append(f"[{start} - {end}] {text}")

    clean_text = "\n".join(clean_parts).strip()
    timestamped_text = "\n".join(timestamped_lines).strip()

    if not clean_text:
        clean_text = "(No se detecto texto en el archivo.)"
    if not timestamped_text:
        timestamped_text = "(No se detecto texto en el archivo.)"

    return clean_text, timestamped_text


def transcribe_file(
    file_path: str | None,
    manual_file_path: str | None,
    model_name: str,
    language: str,
    execution_mode: str,
    progress: gr.Progress = gr.Progress(track_tqdm=True),
) -> tuple[str, str | None, str | None]:
    """Funcion principal llamada por Gradio."""
    try:
        progress(0.02, desc="Validando archivo...")
        if not check_ffmpeg():
            raise RuntimeError(
                "FFmpeg no esta instalado o no esta en el PATH. "
                "Si ya lo instalaste, cierra y vuelve a abrir PowerShell. "
                "Tambien puedes instalarlo manualmente en C:\\ffmpeg\\bin\\ffmpeg.exe."
            )

        source_path = validate_input_file(file_path, manual_file_path)
        gpu_available, gpu_message = detect_cuda_gpu()

        requested_gpu = execution_mode == "GPU NVIDIA"
        if requested_gpu and gpu_available:
            device = "cuda"
            compute_type = "float16"
            active_mode = "GPU NVIDIA"
        elif requested_gpu and not gpu_available:
            device = "cpu"
            compute_type = "int8"
            active_mode = "CPU (automatico: no se detecto GPU CUDA)"
        else:
            device = "cpu"
            compute_type = "int8"
            active_mode = "CPU"

        progress(0.15, desc=f"Cargando modelo {model_name} en {active_mode}...")

        try:
            model = WhisperModel(
                model_name,
                device=device,
                compute_type=compute_type,
            )
        except Exception as exc:
            if requested_gpu and device == "cuda":
                raise RuntimeError(
                    "Fallo al cargar el modelo con GPU NVIDIA/CUDA. "
                    "Prueba el modo CPU desde la interfaz o revisa drivers NVIDIA, "
                    "CUDA y cuDNN. Detalle tecnico: "
                    f"{exc}"
                ) from exc
            raise RuntimeError(f"No se pudo cargar el modelo Whisper: {exc}") from exc

        progress(0.35, desc="Transcribiendo localmente...")

        try:
            segments, info = model.transcribe(
                str(source_path),
                language=language,
                beam_size=5,
                vad_filter=True,
            )
            clean_text, timestamped_text = transcribe_segments(segments)
        except Exception as exc:
            if "Permission denied" in str(exc) or "Errno 13" in str(exc):
                raise RuntimeError(
                    "Windows no permitio leer el archivo seleccionado. "
                    "Si usaste el boton de subir archivo, pega la ruta local directa "
                    "del video en el campo de ruta y vuelve a intentar. "
                    "Tambien verifica que el archivo no este abierto en otro programa. "
                    f"Detalle tecnico: {exc}"
                ) from exc
            if requested_gpu and device == "cuda":
                raise RuntimeError(
                    "Fallo la transcripcion con GPU NVIDIA/CUDA. "
                    "La app sigue abierta: selecciona CPU y vuelve a intentar, "
                    "o revisa drivers NVIDIA, CUDA y cuDNN. Detalle tecnico: "
                    f"{exc}"
                ) from exc
            raise RuntimeError(f"No se pudo transcribir el archivo: {exc}") from exc

        progress(0.85, desc="Guardando archivos...")

        md_path, txt_path, created_at = save_outputs(
            source_path,
            model_name,
            language,
            active_mode,
            clean_text,
            timestamped_text,
        )

        detected_language = getattr(info, "language", language)
        duration = getattr(info, "duration", None)
        duration_text = f"{duration:.1f} segundos" if duration else "no disponible"

        screen_output = f"""Estado: transcripcion completada.
GPU: {gpu_message}
Archivo: {source_path.name}
Modelo utilizado: {model_name}
Idioma solicitado: {language}
Idioma detectado: {detected_language}
Modo de ejecucion: {active_mode}
Duracion detectada: {duration_text}
Fecha de transcripcion: {created_at}

TRANSCRIPCION LIMPIA

{clean_text}

TRANSCRIPCION CON TIMESTAMPS

{timestamped_text}
"""

        progress(1.0, desc="Listo.")
        return screen_output, md_path, txt_path

    except Exception as exc:
        error_message = f"""Error: {exc}

La app no se ha cerrado. Puedes corregir el problema y volver a intentar.

Detalles para diagnostico:
{traceback.format_exc()}
"""
        return error_message, None, None


def build_interface() -> gr.Blocks:
    """Crea la interfaz web local."""
    gpu_available, gpu_message = detect_cuda_gpu()
    default_mode = "GPU NVIDIA" if gpu_available else "CPU"

    with gr.Blocks(title=APP_TITLE) as demo:
        gr.Markdown(
            f"""# {APP_TITLE}

Herramienta local para transcribir audio o video. No usa APIs externas y no sube archivos a internet.

**Estado de GPU:** {gpu_message}
"""
        )

        with gr.Row():
            input_file = gr.File(
                label="Archivo de audio o video",
                file_types=[".mp4", ".mov", ".mkv", ".avi", ".mp3", ".wav", ".m4a"],
                type="filepath",
            )

        manual_path = gr.Textbox(
            label="Ruta local directa del archivo (recomendado para archivos muy grandes)",
            placeholder=r'Ejemplo: D:\VIDEOS-IOT\SEGMENTO 1 ADMINISTRADORES DE REFUGIO\SEGMENTO 2 - VETERINARIOS.mp4',
            lines=1,
        )

        with gr.Row():
            model_choice = gr.Dropdown(
                label="Modelo Whisper",
                choices=["tiny", "base", "small", "medium"],
                value="small",
            )
            language_choice = gr.Dropdown(
                label="Idioma",
                choices=["es", "en"],
                value="es",
            )
            execution_choice = gr.Radio(
                label="Modo de ejecucion",
                choices=["GPU NVIDIA", "CPU"],
                value=default_mode,
            )

        transcribe_button = gr.Button("Transcribir", variant="primary")

        output_text = gr.Textbox(
            label="Salida",
            lines=22,
        )

        with gr.Row():
            md_download = gr.File(label="Descargar Markdown (.md)")
            txt_download = gr.File(label="Descargar texto (.txt)")

        transcribe_button.click(
            fn=transcribe_file,
            inputs=[input_file, manual_path, model_choice, language_choice, execution_choice],
            outputs=[output_text, md_download, txt_download],
        )

    return demo


if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    app = build_interface()
    app.queue()
    app.launch(server_name="127.0.0.1", inbrowser=True)
