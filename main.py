import io
from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from PIL import Image

import clip_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    from pathlib import Path
    if Path("photos/like").exists():
        print("Indexing photos/like/ ...")
        count = clip_engine.index_folder()
        print(f"Done: {count} photos.")
    elif Path("profile.npz").exists():
        clip_engine._load_profile()
        print(f"No photos/like/ folder — loaded profile.npz ({clip_engine._indexed_count} photos).")
    else:
        print("No photos/like/ folder or profile.npz found.")
    yield


app = FastAPI(lifespan=lifespan)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/api/stats")
async def stats():
    return clip_engine.get_stats()


@app.post("/api/predict")
async def predict(files: list[UploadFile] = File(...)):
    if not clip_engine.get_stats()["ready"]:
        raise HTTPException(status_code=400, detail="Index the like/ folder first")

    results = []
    for f in files:
        data = await f.read()
        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            results.append({"name": f.filename, "error": "Failed to open image"})
            continue

        score = clip_engine.score_image(img)
        label = "Like" if score >= 60 else ("Maybe" if score >= 45 else "Unlikely")
        results.append({"name": f.filename, "score": score, "label": label})

    return {"results": results}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
