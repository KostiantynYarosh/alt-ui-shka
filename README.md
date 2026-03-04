# alt-ui-shka

<img width="968" height="794" alt="Image" src="https://github.com/user-attachments/assets/e379c16c-0e17-4ab7-a96b-8052449c208a" />

You give it photos of girls you're into, it figures out your type, then rates new ones. powered by [CLIP](https://github.com/openai/CLIP).

## How it works

1. Put photos you like into `photos/like/`
2. On startup, the service builds a taste profile from CLIP embeddings
3. Upload new photos via the web UI to get a score

## Run with Docker

```bash
# Edit Caddyfile — set your domain
# Put your photos into photos/like/

docker compose up -d
```

Open `https://your-domain.com`.

## Run locally

```bash
pip install -r requirements.txt
python main.py
```

Open `http://localhost:8000`.

## Structure

```
photos/like/         # your reference photos (jpg, png, webp...)
profile.npz          # saved taste profile
embeddings_cache.npz # embedding cache (speeds up restarts)
```

## Requirements

- Python 3.10+
- GPU optional (CPU works, just slower)
