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

PERSON_HEIGHT_M = 1.7
VISIBLE_FRACTION = 0.85
NOTE_MIN_CONFIDENCE = 0.5
PERSON_MIN_CONFIDENCE = 0.3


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

    # Currency model output and person model output are read separately.
    note_found = []
    person_found = []
    if isinstance(result, dict):
        for key, value in result.items():
            if key == "predictions":
                collect(value, note_found, image_h)
            else:
                collect(value, person_found, image_h)

    people = [
        d for d in person_found
        if d[0].lower() == "person" and d[1] >= PERSON_MIN_CONFIDENCE
    ]
    notes = [
        d for d in note_found
        if d[0].lower() != "person" and d[1] >= NOTE_MIN_CONFIDENCE
    ]

    parts = []

    # If a person is seen, ignore the note result. The note model
    # wrongly says fifty rupee note on photos with no note.
    if people:
        box_h = max((p[2] or 0) for p in people)
        if box_h > 0:
            dist = (PERSON_HEIGHT_M * VISIBLE_FRACTION * image_h[0]) / box_h
            dist = max(0.5, round(dist * 2) / 2)
            if dist <= 1:
                parts.append("Person very close")
            else:
                parts.append(f"Person about {dist:g} meters ahead")
        else:
            parts.append("Person detected")
    elif notes:
        best = max(notes, key=lambda x: x[1])[0]
        if "note" not in best.lower():
            best = best + " rupees note"
        parts.append(best)

    if not parts:
        return "Nothing detected"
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
