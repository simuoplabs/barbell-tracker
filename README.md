# Barbell Tracker — Web App

Real-time barbell path tracking. Open on any phone browser — no install required.

---

## Deploy to Railway (5 minutes)

### Step 1 — Push to GitHub

1. Go to [github.com](https://github.com) and sign up / log in
2. Click **New repository** → name it `barbell-tracker` → **Create repository**
3. On your computer, open Terminal (Mac) or Command Prompt (Windows) in this folder:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/barbell-tracker.git
git push -u origin main
```

### Step 2 — Deploy on Railway

1. Go to [railway.app](https://railway.app) → **Login with GitHub**
2. Click **New Project** → **Deploy from GitHub repo**
3. Select your `barbell-tracker` repository
4. Railway automatically detects `Procfile` and `requirements.txt` — just click **Deploy**
5. Wait ~2 minutes for the build to finish

### Step 3 — Get your URL

1. In your Railway project, click **Settings** → **Networking**
2. Click **Generate Domain**
3. You get a URL like: `barbell-tracker-production.up.railway.app`
4. Open that URL on any phone — done ✅

### Step 4 — Future updates

Any time you change code, just run:
```bash
git add .
git commit -m "Update"
git push
```
Railway auto-deploys in about 60 seconds.

---

## Run locally (for in-gym use on local WiFi)

```bash
pip install -r requirements.txt
python server.py
```

Then on your phone (connected to same WiFi), open:
```
http://YOUR_LAPTOP_IP:8000
```

Find your laptop IP:
- Mac: `ipconfig getifaddr en0`
- Windows: `ipconfig` → look for IPv4 Address

---

## How it works

```
Phone camera → JPEG frame (WebSocket) → Server OpenCV tracking
          ↑                                        ↓
    Annotated frame ←────────────────── Path data + velocity
```

The phone captures video and sends frames to the server at ~10fps over WebSocket.
OpenCV detects the barbell using HSV color masking, tracks the path, and streams
the annotated frame back to display on the phone.

---

## Calibrating for your plates

Open the **Settings** tab and use the presets as a starting point:

| Plate type     | Preset         |
|----------------|----------------|
| Silver/chrome  | Silver plates  |
| Black iron     | Black iron     |
| Red bumpers    | Red bumpers    |
| Blue bumpers   | Blue bumpers   |

Fine-tune the Hue/Saturation/Brightness sliders until the green dot locks onto the plate.

---

## Tips for best tracking

- **Camera position**: Side-on to the lifter, 3–5m away
- **Background**: Plain wall behind the bar helps a lot
- **Lighting**: Avoid mixed sunlight + indoor light (flickering causes false detections)
- **Start threshold**: Increase if lift auto-starts too easily; decrease if it misses the start

---

## File structure

```
barbell_web/
├── server.py              # FastAPI + WebSocket backend
├── Procfile               # Railway start command
├── requirements.txt       # Python dependencies
├── .gitignore
├── static/
│   └── index.html         # Full mobile-first frontend (single file)
├── tracker/
│   └── barbell_tracker.py # OpenCV detection engine
└── data/
    ├── athlete_manager.py # Athlete profiles
    └── exporter.py        # CSV/JSON export
```
