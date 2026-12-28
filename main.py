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
NOTE_MIN_CONFIDENCE = 0.4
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
    if isinstance(result, list) and result:
        result = result[0]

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

    strong_note = any(n[1] >= NOTE_STRONG_CONFIDENCE for n in notes)

    if people and not strong_note:
        box_h = max((p[2] or 0) for p in people)
        if box_h > 0:
            dist = (PERSON_HEIGHT_M * VISIBLE_FRACTION * image_h[0]) / box_h
            dist = max(0.5, round(dist * 2) / 2)
            if dist <= 1:
                return "Person very close"
            return f"Person about {dist:g} meters ahead"
        return "Person detected"

    if notes:
        return max(notes, key=lambda x: x[1])[0]

    return "Nothing detected"


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    global latest
    data = await file.read()
    print("UPLOAD SIZE:", len(data), flush=True)

    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        img.thumbnail((1024, 1024))
    except Exception as e:
        print("BAD IMAGE:", e, flush=True)
        latest = {"message": "Bad image", "id": latest["id"] + 1}
        return latest

    print("IMAGE SIZE:", img.size, flush=True)

    result = await run_in_threadpool(
        client.run_workflow,
        workspace_name="chithras-workspace-r0bhm",
        workflow_id="indian-currency-notes-s6i0c",
        images={"image": img},
        use_cache=False,
    )

    print("RAW RESULT:", json.dumps(result, default=str)[:1500], flush=True)

    latest = {"message": make_message(result), "id": latest["id"] + 1}
    return latest


@app.get("/latest")
def get_latest():
    return latest
