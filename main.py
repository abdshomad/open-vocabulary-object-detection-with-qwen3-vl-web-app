"""FastAPI service wrapping the Qwen3-VL open vocabulary detection notebook.

The server exposes a single /detect endpoint that accepts an uploaded image and
text target, runs the Qwen3-VL vision-language model, and returns the raw model
response together with parsed detection metadata derived via supervision's
Detections helper.
"""

from __future__ import annotations

import base64
import io
import os
import json
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Union

import mimetypes

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from PIL import Image
import cv2
import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
import supervision as sv


BASE_DIR = Path(__file__).resolve().parent
MODEL_ID = os.getenv("QWEN_MODEL_ID", "Qwen/Qwen3-VL-8B-Instruct")
HF_TOKEN = os.getenv("HF_TOKEN")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SAMPLE_IMAGE_DIR = BASE_DIR / "SAMPLE-IMAGES"
SAMPLE_VIDEO_DIR = BASE_DIR / "SAMPLE-VIDEOS"
SAMPLE_IMAGE_DIR.mkdir(exist_ok=True)
SAMPLE_VIDEO_DIR.mkdir(exist_ok=True)

IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")
VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".mov", ".avi", ".mkv", ".webm")

SAMPLE_SELECTION_TEXT: Dict[str, str] = {
    "karung": "bag, sack, karung",
}


def _list_sample_directory(directory: Path, extensions: tuple[str, ...]) -> Dict[str, Path]:
    samples: Dict[str, Path] = {}
    if not directory.exists():
        return samples
    for entry in directory.iterdir():
        if entry.is_file() and entry.suffix.lower() in extensions:
            samples[entry.stem] = entry
    return samples


def get_sample_images() -> Dict[str, Path]:
    return _list_sample_directory(SAMPLE_IMAGE_DIR, IMAGE_EXTENSIONS)


def get_sample_videos() -> Dict[str, Path]:
    return _list_sample_directory(SAMPLE_VIDEO_DIR, VIDEO_EXTENSIONS)


def sanitize_stem(value: Optional[str]) -> str:
    base = Path(value or "upload").stem or "upload"
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in base)
    safe = safe.strip("-_") or "upload"
    return safe


def build_detection_result_filename(original_filename: Optional[str]) -> str:
    return f"{sanitize_stem(original_filename)}-detection-result.mp4"


def build_sample_payload(sample_map: Dict[str, Path], media_type: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    base_url = "/sample-image" if media_type == "image" else "/sample-video"
    thumbnail_url = (
        "/sample-image"
        if media_type == "image"
        else "/sample-video-thumbnail"
    )
    for name in sorted(sample_map.keys()):
        path = sample_map[name]
        mime_type = (
            mimetypes.guess_type(path.name)[0]
            or ("image/jpeg" if media_type == "image" else "video/mp4")
        )
        payload: Dict[str, Any] = {
            "name": name,
            "filename": path.name,
            "media_type": media_type,
            "mime_type": mime_type,
            "url": f"{base_url}/{name}",
            "download_url": f"{base_url}/{name}",
            "thumbnail_url": f"{thumbnail_url}/{name}?size=220",
        }
        selection_text = SAMPLE_SELECTION_TEXT.get(name)
        if selection_text:
            payload["selection_text"] = selection_text
        items.append(payload)
    return items

TARGET_SUGGESTIONS: List[str] = [
    "yellow taxi",
    "taxi",
    "man, woman",
    "albert and marie",
    "person between albert and marie",
    "hat",
    "cane",
    "people in front row",
    "player in red",
    "player in white",
    "player #7",
    "player new york knicks",
    "player about to shoot",
    "player new yourk knicks on bench",
    "sponsor logo",
]

app = FastAPI(title="Qwen3-VL Open Vocabulary Detection")
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
RESULTS_DIR = STATIC_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def load_processor_and_model() -> tuple[AutoProcessor, AutoModelForImageTextToText]:
    processor = AutoProcessor.from_pretrained(MODEL_ID, token=HF_TOKEN)
    model_dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        token=HF_TOKEN,
        torch_dtype=model_dtype,
    ).to(DEVICE)
    model.eval()
    return processor, model


processor, model = load_processor_and_model()


COLOR = sv.ColorPalette.from_hex(
    [
        "#ffff00",
        "#ff9b00",
        "#ff66ff",
        "#3399ff",
        "#ff66b2",
        "#ff8080",
        "#b266ff",
        "#9999ff",
        "#66ffff",
        "#33ff99",
        "#66ff66",
        "#99ff00",
    ]
)


def annotate_image(
    image: Image.Image,
    detections: sv.Detections,
    smart_position: bool = True,
) -> Image.Image:
    text_scale = sv.calculate_optimal_text_scale(resolution_wh=image.size)
    thickness = sv.calculate_optimal_line_thickness(resolution_wh=image.size)

    color_by_class = detections.class_id is not None
    box_annotator = sv.BoxAnnotator(
        color=COLOR,
        color_lookup=sv.ColorLookup.CLASS if color_by_class else sv.ColorLookup.INDEX,
        thickness=thickness,
    )
    label_annotator = sv.LabelAnnotator(
        color=COLOR,
        color_lookup=sv.ColorLookup.CLASS if color_by_class else sv.ColorLookup.INDEX,
        text_color=sv.Color.BLACK,
        text_scale=text_scale,
        text_thickness=max(thickness - 1, 1),
        smart_position=smart_position,
    )

    annotated_image = image.copy()
    annotated_image = box_annotator.annotate(annotated_image, detections)
    return label_annotator.annotate(annotated_image, detections)


def run_qwen_detection(
    image: Image.Image,
    target: str,
    max_new_tokens: int = 512,
) -> str:
    prompt = (
        f"Outline the position of {target} and output all the coordinates in JSON format."
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
        )

    trimmed = [g[len(i):] for i, g in zip(inputs.input_ids, generated)]
    text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
    return text


def encode_image_to_base64(image: Image.Image, format: str = "JPEG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    buffer.seek(0)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def dump_bytes_to_tempfile(data: bytes, suffix: str = ".mp4") -> Path:
    tmp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp_file.write(data)
    tmp_file.flush()
    tmp_path = Path(tmp_file.name)
    tmp_file.close()
    return tmp_path


def stream_json_line(payload: Dict[str, Any]) -> bytes:
    return (json.dumps(payload) + "\n").encode("utf-8")


def infer_media_kind(
    content_type: Optional[str], filename: Optional[str]
) -> Optional[str]:
    if content_type:
        if content_type.startswith("image/"):
            return "image"
        if content_type.startswith("video/"):
            return "video"

    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix in IMAGE_EXTENSIONS:
            return "image"
        if suffix in VIDEO_EXTENSIONS:
            return "video"
    return None


def extract_first_frame_from_video_path(path: Path) -> Image.Image:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise HTTPException(status_code=500, detail="Unable to open video sample.")

    frame = None
    for _ in range(30):
        success, candidate = capture.read()
        if not success:
            break
        if candidate is not None:
            frame = candidate
            break
    capture.release()

    if frame is None:
        raise HTTPException(status_code=500, detail="Could not read a frame from video.")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame_rgb)


def _slice_detection_data(value: Any, idx: int) -> Any:
    try:
        if isinstance(value, (list, tuple)):
            return value[idx]
        if hasattr(value, "__getitem__") and not isinstance(value, (str, bytes)):
            return value[idx]
    except Exception:
        return value
    return value


def _get_detection_field(data: Dict[str, Any], keys: List[str]) -> Optional[Any]:
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return None


def detections_to_payload(detections: sv.Detections) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    num_detections = len(detections)
    class_names: Optional[Any] = _get_detection_field(
        detections.data, ["class_name", "label", "text"]
    )
    confidences: Optional[Any] = getattr(detections, "confidence", None)

    for idx in range(num_detections):
        xyxy = detections.xyxy[idx].tolist()
        record: Dict[str, Any] = {
            "bbox_xyxy": {
                "x_min": xyxy[0],
                "y_min": xyxy[1],
                "x_max": xyxy[2],
                "y_max": xyxy[3],
            }
        }
        if class_names is not None and idx < len(class_names):
            record["label"] = class_names[idx]
        elif detections.class_id is not None and idx < len(detections.class_id):
            record["class_id"] = int(detections.class_id[idx])

        if confidences is not None and idx < len(confidences):
            record["confidence"] = float(confidences[idx])

        if detections.data:
            record["data"] = {
                key: _slice_detection_data(value, idx)
                for key, value in detections.data.items()
            }

        payload.append(record)
    return payload


def video_detection_stream(
    data: bytes,
    filename: Optional[str],
    target: str,
    max_new_tokens: int,
) -> Iterable[bytes]:
    suffix = Path(filename or "upload.mp4").suffix or ".mp4"
    temp_video_path = dump_bytes_to_tempfile(data, suffix=suffix)
    capture = cv2.VideoCapture(str(temp_video_path))
    if not capture.isOpened():
        capture.release()
        temp_video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Invalid video file.")

    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

    result_filename = build_detection_result_filename(filename)
    result_path = RESULTS_DIR / result_filename
    if result_path.exists():
        result_path.unlink()
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(result_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        temp_video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="Unable to initialize video writer.")

    frame_results: List[Dict[str, Any]] = []
    frame_index = 0

    yield stream_json_line(
        {
            "type": "meta",
            "media_kind": "video",
            "total_frames": total_frames,
        }
    )

    try:
        while True:
            success, frame_bgr = capture.read()
            if not success:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            response_text = run_qwen_detection(pil_image, target, max_new_tokens)
            detections = sv.Detections.from_vlm(
                vlm=sv.VLM.QWEN_3_VL,
                result=response_text,
                resolution_wh=pil_image.size,
            )
            payload = detections_to_payload(detections)
            annotated_image = annotate_image(image=pil_image.copy(), detections=detections)
            annotated_bgr = cv2.cvtColor(np.array(annotated_image), cv2.COLOR_RGB2BGR)
            writer.write(annotated_bgr)

            frame_results.append(
                {
                    "frame_index": frame_index,
                    "raw_response": response_text,
                    "detections": payload,
                }
            )
            frame_index += 1

            yield stream_json_line(
                {
                    "type": "progress",
                    "media_kind": "video",
                    "current_frame": frame_index,
                    "total_frames": total_frames or frame_index,
                }
            )
    finally:
        capture.release()
        writer.release()
        temp_video_path.unlink(missing_ok=True)

    video_summary = {
        "total_frames": frame_index,
        "fps": fps,
        "frame_size": {"width": width, "height": height},
        "result_video_filename": result_filename,
        "result_video_url": f"/static/results/{result_filename}",
    }
    yield stream_json_line(
        {
            "type": "result",
            "media_kind": "video",
            "data": {
                "model_id": MODEL_ID,
                "device": DEVICE,
                "target": target,
                "media_kind": "video",
                "video": video_summary,
                "frames": frame_results,
            },
        }
    )


@app.post("/detect", response_model=None)
async def detect(
    file: UploadFile = File(..., description="Image file to analyze"),
    target: str = Form(..., description="Text description to ground, e.g. 'yellow taxi'"),
    max_new_tokens: int = Form(
        512, description="Maximum number of tokens to generate in response"
    ),
) -> Any:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    media_kind = infer_media_kind(file.content_type, file.filename)
    if media_kind not in {"image", "video"}:
        raise HTTPException(
            status_code=400, detail="Uploaded file must be an image or a video."
        )

    if media_kind == "video":
        return StreamingResponse(
            video_detection_stream(
                data=data,
                filename=file.filename,
                target=target,
                max_new_tokens=max_new_tokens,
            ),
            media_type="application/x-ndjson",
        )

    try:
        image = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file.") from exc

    response_text = run_qwen_detection(image, target, max_new_tokens)

    detections = sv.Detections.from_vlm(
        vlm=sv.VLM.QWEN_3_VL,
        result=response_text,
        resolution_wh=image.size,
    )

    payload = detections_to_payload(detections)
    annotated_image = annotate_image(image=image.copy(), detections=detections)
    annotated_base64 = encode_image_to_base64(annotated_image, format="JPEG")

    return {
        "model_id": MODEL_ID,
        "device": DEVICE,
        "target": target,
        "media_kind": "image",
        "image_size": {"width": image.size[0], "height": image.size[1]},
        "raw_response": response_text,
        "detections": payload,
        "annotated_image_base64": annotated_base64,
        "annotated_image_format": "jpeg",
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "model_id": MODEL_ID, "device": DEVICE}


@app.get("/sample-images")
def list_sample_images() -> List[Dict[str, Any]]:
    return build_sample_payload(get_sample_images(), "image")


@app.get("/sample-videos")
def list_sample_videos() -> List[Dict[str, Any]]:
    return build_sample_payload(get_sample_videos(), "video")


@app.get("/sample-media")
def list_sample_media() -> List[Dict[str, Any]]:
    items = build_sample_payload(get_sample_images(), "image")
    items.extend(build_sample_payload(get_sample_videos(), "video"))
    items.sort(key=lambda entry: entry["name"])
    return items


@app.get("/sample-targets")
def list_sample_targets() -> Dict[str, List[str]]:
    return {"targets": TARGET_SUGGESTIONS}


@app.get("/sample-image/{name}")
def serve_sample_image(
    name: str,
    size: Optional[int] = Query(
        default=None,
        ge=32,
        le=2000,
        description="Optional square thumbnail size in pixels.",
    ),
) -> Response:
    sample_images = get_sample_images()
    if name not in sample_images:
        raise HTTPException(status_code=404, detail="Sample image not found.")
    path = sample_images[name]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample image file missing on disk.")
    if size is not None:
        with Image.open(path) as pil_image:
            image = pil_image.convert("RGB")
        image.thumbnail((size, size))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        buffer.seek(0)
        return Response(buffer.getvalue(), media_type="image/jpeg")
    return FileResponse(path)


@app.get("/sample-video/{name}")
def serve_sample_video(name: str) -> FileResponse:
    sample_videos = get_sample_videos()
    if name not in sample_videos:
        raise HTTPException(status_code=404, detail="Sample video not found.")
    path = sample_videos[name]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample video file missing on disk.")
    media_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
    return FileResponse(path, media_type=media_type)


@app.get("/sample-video-thumbnail/{name}")
def serve_sample_video_thumbnail(
    name: str,
    size: Optional[int] = Query(
        default=220,
        ge=32,
        le=2000,
        description="Optional square thumbnail size in pixels.",
    ),
) -> Response:
    sample_videos = get_sample_videos()
    if name not in sample_videos:
        raise HTTPException(status_code=404, detail="Sample video not found.")
    path = sample_videos[name]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample video file missing on disk.")

    image = extract_first_frame_from_video_path(path).convert("RGB")
    if size is not None:
        image.thumbnail((size, size))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    return Response(buffer.getvalue(), media_type="image/jpeg")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(Path(STATIC_DIR / "index.html").read_text(encoding="utf-8"))

