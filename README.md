# Elemental Wizard — Collector Only

This is a **standalone data-collection service**. It does not contain or run the React game, the game WebSocket, OpenCV, or the Python camera pipeline.

## Run locally (Windows PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r server/collector_requirements.txt
python run_collector.py
```

Open `http://127.0.0.1:8000/`. The page is also available at `/collector.html`.

The participant opens the page on their phone, enters a pseudonymous Participant ID, grants camera permission, and follows the nine guided static-gesture steps. The browser uses MediaPipe Tasks Vision to extract 21 hand landmarks. Only landmark coordinates, gesture labels, pseudonymous participant IDs, and recording-segment IDs are sent to the server; no photo or video is uploaded.

Each participant is prompted to provide 100 samples per class (900 total), across five rounds. The server appends the samples to `train/data/collector_<ID>.csv`.

## Deploy to Render

1. Push this folder to a GitHub repository.
2. In Render, choose **New → Blueprint**, then connect that repository.
3. Render reads `render.yaml`, installs the small collector dependencies, and starts only `run_collector.py`.
4. The configured persistent disk is mounted at `train/data`, so collected CSV files survive restarts and redeployments.
5. After deployment, open the generated HTTPS address and test one participant before sharing it widely.

**Storage note:** persistent disks may require a paid hosting plan. Do not collect the real dataset on a host whose filesystem is ephemeral; files can disappear when the service restarts or redeploys. Confirm that the disk is attached and writable first.

## API

- `GET /api/collector/health`
- `POST /api/collector/samples`
- `GET /api/docs`

## Train after collection

Download the CSV files from `train/data` and put them into the full Elemental Wizard project's `train/data` folder. Then, in the full project, install its training requirements and run:

```bash
python train/train.py
```

The standalone package also includes `train/train.py` and the exact `features.py` / `gestures.py` used by the training pipeline. To train inside this package instead:

```bash
pip install -r train/requirements.txt
python train/train.py
```

Use pseudonymous IDs (P01, P02, ...), obtain consent, and review class/participant counts and cross-person results. The `none` label means a different visible hand pose, not an empty camera frame.
