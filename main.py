import os
import io
import json
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.concurrency import run_in_threadpool
from inference_sdk import InferenceHTTPClient
from PIL import Image, ImageOps

app = FastAPI()

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=os.environ["ROBOFLOW_API_KEY"]
)

latest = {"message": "No detection yet", "id": 0}

PERSON_HEIGHT_M = 1.7
VISIBLE_FRACTION = 0.85
NOTE_MIN_CONFIDENCE = 0.1
NOTE_STRONG_CONFIDENCE = 0.6
PERSON_MIN_CONFIDENCE = 0.3
PERSON_CLASSES = ("person", "people", "human")


def collect(obj, found, image_h):
    if isinstance(obj, dict):
        img = obj.get("image")
        if isinstance(img, dict) and img.get("height"):
            image_h[0] = img["height"]
        if "class" in obj and "confidence" in obj:
            found.append(
                (str(obj["class"]), obj["confidence"], obj.get("height"))
            )
        for v in obj.values():
            collect(v, found, image_h)
    elif isinstance(obj, list):
        for v in obj:
            collect(v, found, image_h)


def make_message(result):
    image_h = [480]
    everything = []
    collect(result, everything, image_h)

    print("DETECTIONS:", everything, flush=True)

    people = [
        d for d in everything
        if d[0].lower() in PERSON_CLASSES
        and d[1] >= PERSON_MIN_CONFIDENCE
    ]
    notes = [
        d for d in everything
        if "rupee" in d[0].lower()
        and d[1] >= NOTE_MIN_CONFIDENCE
    ]

    best = max(notes, key=lambda x: x[1]) if notes else None

    if best and best[1] >= NOTE_STRONG_CONFIDENCE:
        return best[0]

    if people:
        box_h = max((p[2] or 0) for p in people)
        if box_h > 0:
            dist = (PERSON_HEIGHT_M * VISIBLE_FRACTION * image_h[0]) / box_h
            dist = max(0.5, round(dist * 2) / 2)
            if dist <= 1:
                return "Person very close"
            return f"Person about {dist:g} meters ahead"
        return "Person detected"

    if best:
        return "Note not clear, show again"

    return "Nothing detected"


def run_model(img):
    result = client.run_workflow(
        workspace_name="chithras-workspace-r0bhm",
        workflow_id="indian-currency-notes-s6i0c",
        images={"image": img},
        parameters={"confidence": 0.1},
        use_cache=False,
    )
    found = []
    collect(result, found, [0])
    score = max(
        (c for name, c, h in found if "rupee" in name.lower()),
        default=0,
    )
    print("RAW RESULT:", json.dumps(result, default=str)[:1500], flush=True)
    return result, score


def run_all_angles(img):
    upright, score = run_model(img)
    best, best_score = upright, score

    for angle in (90, 270):
        if best_score >= NOTE_STRONG_CONFIDENCE:
            break
        result, score = run_model(img.rotate(angle, expand=True))
        print("ANGLE", angle, "score", score, flush=True)
        if score > best_score:
            best, best_score = result, score

    return best if best_score >= NOTE_MIN_CONFIDENCE else upright


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    global latest
    data = await file.read()

    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        img.thumbnail((1024, 1024))
    except Exception as e:
        print("BAD IMAGE:", e, flush=True)
        latest = {"message": "Bad image", "id": latest["id"] + 1}
        return latest

    result = await run_in_threadpool(run_all_angles, img)

    latest = {"message": make_message(result), "id": latest["id"] + 1}
    return latest


@app.get("/latest")
def get_latest():
    return latest
