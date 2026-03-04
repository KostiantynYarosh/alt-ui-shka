from pathlib import Path
import json
import numpy as np
from PIL import Image

PHOTOS_DIR = Path("photos/like")
PROFILE_FILE = Path("profile.npz")
CACHE_FILE = Path("embeddings_cache.npz")   # filename → embedding
CACHE_META_FILE = Path("embeddings_cache.json")  # filename → mtime

_model = None
_preprocess = None
_device = None

_mean_vec: np.ndarray | None = None
_sim_low: float = 0.0
_sim_high: float = 1.0
_indexed_count: int = 0

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _load_model():
    global _model, _preprocess, _device
    if _model is None:
        import torch
        import clip
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        _model, _preprocess = clip.load("ViT-B/32", device=_device)
        _model.eval()


def _encode_image(img: Image.Image) -> np.ndarray:
    import torch
    _load_model()
    tensor = _preprocess(img).unsqueeze(0).to(_device)
    with torch.no_grad():
        features = _model.encode_image(tensor)
        features = features / features.norm(dim=-1, keepdim=True)
    return features.cpu().numpy()[0]


def _load_cache() -> tuple[dict, dict]:
    """Returns (meta: {name: mtime}, embeddings: {name: ndarray})"""
    meta = {}
    embeddings = {}
    if CACHE_META_FILE.exists():
        meta = json.loads(CACHE_META_FILE.read_text())
    if CACHE_FILE.exists() and meta:
        data = np.load(CACHE_FILE)
        embeddings = {k: data[k] for k in data.files}
    return meta, embeddings


def _save_cache(meta: dict, embeddings: dict):
    CACHE_META_FILE.write_text(json.dumps(meta))
    if embeddings:
        np.savez(CACHE_FILE, **embeddings)


def index_folder() -> int:
    global _mean_vec, _sim_low, _sim_high, _indexed_count

    _load_model()
    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)

    paths = [p for p in PHOTOS_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS]
    if not paths:
        _mean_vec = None
        _indexed_count = 0
        if PROFILE_FILE.exists():
            PROFILE_FILE.unlink()
        return 0

    cache_meta, cache_embs = _load_cache()
    new_meta = {}
    new_embs = {}
    fresh = 0

    for path in paths:
        key = path.name
        mtime = str(path.stat().st_mtime)
        new_meta[key] = mtime

        if cache_meta.get(key) == mtime and key in cache_embs:
            # use cached embedding
            new_embs[key] = cache_embs[key]
        else:
            try:
                emb = _encode_image(Image.open(path).convert("RGB"))
                new_embs[key] = emb
                fresh += 1
            except Exception:
                pass

    if not new_embs:
        _mean_vec = None
        _indexed_count = 0
        return 0

    if fresh > 0:
        print(f"  Encoded new photos: {fresh}, from cache: {len(new_embs) - fresh}")
        _save_cache(new_meta, new_embs)
    else:
        print(f"  All {len(new_embs)} photos from cache.")

    stack = np.stack(list(new_embs.values()))
    mean_vec = stack.mean(axis=0)
    mean_vec = mean_vec / np.linalg.norm(mean_vec)

    sims = stack @ mean_vec
    mu, sigma = sims.mean(), sims.std()
    sim_low = float(mu - 3 * sigma)
    sim_high = float(mu)

    _mean_vec = mean_vec
    _sim_low = sim_low
    _sim_high = sim_high
    _indexed_count = len(new_embs)

    np.savez(PROFILE_FILE, mean_vec=mean_vec, sim_low=[sim_low], sim_high=[sim_high])
    return _indexed_count


def _load_profile():
    global _mean_vec, _sim_low, _sim_high, _indexed_count
    if _mean_vec is not None:
        return
    if not PROFILE_FILE.exists():
        return
    data = np.load(PROFILE_FILE)
    _mean_vec = data["mean_vec"]
    _sim_low = float(data["sim_low"][0])
    _sim_high = float(data["sim_high"][0])
    _indexed_count = sum(1 for p in PHOTOS_DIR.iterdir() if p.suffix.lower() in IMAGE_EXTS) if PHOTOS_DIR.exists() else 0


def score_image(img: Image.Image) -> float:
    _load_profile()
    if _mean_vec is None:
        return 0.0
    emb = _encode_image(img)
    sim = float(emb @ _mean_vec)
    score = (sim - _sim_low) / (_sim_high - _sim_low)
    return round(float(np.clip(score, 0.0, 1.0)) * 100, 1)


def get_stats() -> dict:
    _load_profile()
    return {
        "indexed": _indexed_count,
        "ready": _mean_vec is not None,
    }
