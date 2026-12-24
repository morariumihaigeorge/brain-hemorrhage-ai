# Deploying the Web App for Free on Hugging Face Spaces

This app is designed to run on a **free Hugging Face Space** (CPU Basic, 16 GB RAM, 0 GPU cost).
Model weights are downloaded automatically from Hugging Face Hub at startup — they are **never**
stored in the Git repository.

## Option A — Permanent Free Web Link (Hugging Face Spaces, 2 minutes)

1. Create a free account at https://huggingface.co and click **New Space**.
2. Choose:
   - **Space name:** `brain-hemorrhage-ai`
   - **SDK:** `Docker` (uses our `Dockerfile` — most reproducible!) or `Gradio`
   - **Hardware:** `CPU basic (free)` (or `ZeroGPU` / `T4` if you want faster inference)
   - **Visibility:** Public (so anyone with the link can try it) or Private
3. Push this repository to the Space (or upload `Dockerfile`, `pyproject.toml`, `requirements.txt`, `src/`, `app/`).
4. Optional: in the Space **Settings → Variables**, set:
   - `ICH_SEQUENCE_CKPT` — path or HF-downloaded file of your fine-tuned Stage-1 BiGRU checkpoint
   - `ICH_CALIBRATION_PATH` — your `calibration.json`
   - `ICH_SEVERITY_CKPT` — your trained Stage-2 severity checkpoint
5. Your app will be live at `https://huggingface.co/spaces/<your-username>/brain-hemorrhage-ai`.

## Option B — Instant Public Link from Google Colab (Zero Setup)

Run `notebooks/04_launch_or_deploy_app.ipynb` in Google Colab — it launches `python app/app.py --share`
on Colab's free T4 GPU and prints a live `https://xxxx.gradio.live` link you can share immediately!
