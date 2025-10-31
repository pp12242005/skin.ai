# Skin Type AI (Streamlit)

A simple, aesthetic web app that scans a face photo (webcam or upload), estimates skin type (oily, dry, combination, normal, sensitive), and provides tailored tips.

## Features
- Webcam or image upload
- Face detection and landmark-based region sampling (forehead, cheeks, nose)
- Heuristic analysis for oiliness, dryness, redness, combination
- Clean, aesthetic UI with light/dark themes

## Quick Start

1) Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
. .venv/Scripts/activate
```

2) Install dependencies

```bash
pip install -r requirements.txt
```

3) Run the app

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal.

## Notes & Limitations
- Works best with a clear, front-facing, well-lit selfie.
- Heuristics are indicative, not medical advice.
- For best results, avoid makeup or filters and use diffuse lighting.

## Structure
- `app.py`: Streamlit UI and inference pipeline
- `skin_tips.py`: Tips per skin type
- `styles.css`: Aesthetic styling

## Troubleshooting
- If the webcam doesn’t show, use the image upload option.
- If `mediapipe` fails on Windows, ensure you have a recent `pip` and `wheel`:
  ```bash
  python -m pip install --upgrade pip wheel
  ```
- If no face is detected, try a brighter environment and remove glasses.

