import os
from fastapi import FastAPI, File, UploadFile
from inference_sdk import InferenceHTTPClient

app = FastAPI()

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key=os.environ["ROBOFLOW_API_KEY"]
)

latest = {"message": "No detection yet"}


def make_message(result):
    # Walk through the workflow result and collect the detected class names
    names = []

    def walk(obj):
        if isinstance(obj, dict):
            if "class" in obj and "confidence" in obj:
                names.append((obj["class"], obj["confidence"]))
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(result)

    if not names:
        return "No note detected"

    best = max(names, key=lambda x: x[1])[0]
    return best + " rupees note"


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

    latest = {"message": make_message(result)}
    return latest


@app.get("/latest")
def get_latest():
    return latest
