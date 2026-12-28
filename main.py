import os
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from inference_sdk import InferenceHTTPClient

app = FastAPI()

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=os.environ["ROBOFLOW_API_KEY"]
)

latest = {"message": "No detection yet", "id": 0}

# Average person height in meters, and a fudge factor
# for how much of the body the camera usually sees.
PERSON_HEIGHT_M = 1.7
VISIBLE_FRACTION = 0.85

# Lowered from 0.5 so weaker detections are not thrown away.
MIN_CONFIDENCE = 0.3


def make_message(result):
    detections = []  # (class, confidence, box_height)
    image_h = [480]

    def walk(obj):
        if isinstance(obj, dict):
            img = obj.get("image")
            if isinstance(img, dict) and "height" in img:
                image_h[0] = img["height"]
            if "class" in obj and "confidence" in obj:
                detections.append(
                    (str(obj["class"]), obj["confidence"], obj.get("height"))
                )
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(result)

    detections = [d for d in detections if d[1] >= MIN_CONFIDENCE]
    if not detections:
        return "Nothing detected"

    parts = []

    # best note
    notes = [d for d in detections if d[0].lower() != "person"]
    if notes:
        best = max(notes, key=lambda x: x[1])[0]
        if "note" not in best.lower():
            best = best + " rupees note"
        parts.append(best)

    # nearest person, with a rough distance
    people = [d for d in detections if d[0].lower() == "person"]
    if people:
        box_h = max((p[2] or 0) for p in people)
        if box_h > 0:
            dist = (PERSON_HEIGHT_M * VISIBLE_FRACTION * image_h[0]) / box_h
            dist = max(0.5, round(dist * 2) / 2)  # nearest half meter
            if dist <= 1:
                parts.append("Person very close")
            else:
                parts.append(f"Person about {dist:g} meters ahead")
        else:
            parts.append("Person detected")

    return ". ".join(parts)


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    global latest
    data = await file.read()
    with open("frame.jpg", "wb") as f:
        f.write(data)

    result = client.run_workflow(
        workspace_name="chithras-workspace-r0bhm",
        workflow_id="indian-currency-notes-s6i0c",
        images={"image": "frame.jpg"},
        use_cache=False
    )

    latest = {"message": make_message(result), "id": latest["id"] + 1}
    return latest


@app.get("/latest")
def get_latest():
    return latest
