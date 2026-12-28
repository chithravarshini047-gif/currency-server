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


def make_message(result):
    detections = []

    def walk(obj):
        if isinstance(obj, dict):
            if "class" in obj and "confidence" in obj:
                detections.append((str(obj["class"]), obj["confidence"]))
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(result)

    # ignore weak detections
    detections = [d for d in detections if d[1] >= 0.5]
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

    # person
    if any(d[0].lower() == "person" for d in detections):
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