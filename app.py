import io
import numpy as np
import cv2
from PIL import Image
import streamlit as st

try:
	import mediapipe as mp
except Exception:
	mp = None

from skin_tips import SKIN_TIPS


# ---------------------------
# UI Setup
# ---------------------------
st.set_page_config(page_title="Skin Type AI", page_icon="💫", layout="wide")

# Load CSS
try:
	with open("styles.css", "r", encoding="utf-8") as f:
		st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
	pass


def to_cv2(image: Image.Image) -> np.ndarray:
	arr = np.array(image.convert("RGB"))
	return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def to_pil(img_bgr: np.ndarray) -> Image.Image:
	rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
	return Image.fromarray(rgb)


def detect_face_landmarks(image_bgr: np.ndarray):
	if mp is None:
		return None
	mp_face_mesh = mp.solutions.face_mesh
	with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=False, min_detection_confidence=0.5) as face_mesh:
		rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
		res = face_mesh.process(rgb)
		if not res.multi_face_landmarks:
			return None
		landmarks = res.multi_face_landmarks[0]
		return landmarks


def landmarks_bbox(landmarks, width: int, height: int):
	xs, ys = [], []
	for lm in landmarks.landmark:
		xs.append(int(lm.x * width))
		ys.append(int(lm.y * height))
	x_min, x_max = max(min(xs), 0), min(max(xs), width - 1)
	y_min, y_max = max(min(ys), 0), min(max(ys), height - 1)
	return x_min, y_min, x_max, y_max


def crop_region(img: np.ndarray, rect):
	x1, y1, x2, y2 = rect
	x1 = int(max(0, min(img.shape[1]-1, x1)))
	y1 = int(max(0, min(img.shape[0]-1, y1)))
	x2 = int(max(0, min(img.shape[1], x2)))
	y2 = int(max(0, min(img.shape[0], y2)))
	if x2 <= x1 or y2 <= y1:
		return None
	return img[y1:y2, x1:x2]


def compute_metrics(bgr: np.ndarray) -> dict:
	if bgr is None or bgr.size == 0:
		return {"brightness": 0.0, "saturation": 0.0, "texture": 0.0, "redness": 0.0}
	hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
	v = hsv[:, :, 2].astype(np.float32) / 255.0
	s = hsv[:, :, 1].astype(np.float32) / 255.0
	gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
	lap = cv2.Laplacian(gray, cv2.CV_64F)
	tex = float(lap.var())
	# Normalize texture roughly to 0..1 using soft scaling
	texture = 1.0 - np.exp(-tex / 200.0)

	b, g, r = cv2.split(bgr.astype(np.float32))
	avg_gb = (g + b) / 2.0
	redness_raw = r - avg_gb
	# Normalize redness to 0..1 based on softplus-ish scaling
	redness = float(np.mean(1.0 / (1.0 + np.exp(-redness_raw / 20.0))))

	return {
		"brightness": float(np.mean(v)),
		"saturation": float(np.mean(s)),
		"texture": texture,
		"redness": redness,
	}


def classify_skin(metrics: dict) -> tuple[str, dict]:
	# metrics contains per-region stats
	fore = metrics["forehead"]
	nose = metrics["nose"]
	cheek_l = metrics["cheek_left"]
	cheek_r = metrics["cheek_right"]

	def oil_index(m):
		# Higher brightness and lower saturation correlate with shininess
		return m["brightness"] - 0.4 * m["saturation"]

	t_zone_oil = (oil_index(fore) + oil_index(nose)) / 2.0
	cheeks_oil = (oil_index(cheek_l) + oil_index(cheek_r)) / 2.0
	oil_diff = t_zone_oil - cheeks_oil

	avg_texture = np.mean([fore["texture"], nose["texture"], cheek_l["texture"], cheek_r["texture"]])
	cheeks_redness = (cheek_l["redness"] + cheek_r["redness"]) / 2.0

	# Thresholds (heuristic; tuned for typical webcam selfies)
	OILY_HIGH = 0.52
	DRY_TEXTURE = 0.45
	REDNESS_SENSITIVE = 0.62
	COMBO_DIFF = 0.08

	# Priority: sensitive -> combination -> oily -> dry -> normal
	if cheeks_redness > REDNESS_SENSITIVE and avg_texture < 0.75:
		label = "sensitive"
	elif oil_diff > COMBO_DIFF and t_zone_oil > 0.44:
		label = "combination"
	elif t_zone_oil > OILY_HIGH and cheeks_oil > 0.48:
		label = "oily"
	elif avg_texture > DRY_TEXTURE and np.mean([m["brightness"] for m in [fore, cheek_l, cheek_r]]) < 0.55:
		label = "dry"
	else:
		label = "normal"

	return label, {
		"t_zone_oil": t_zone_oil,
		"cheeks_oil": cheeks_oil,
		"oil_diff": oil_diff,
		"avg_texture": float(avg_texture),
		"cheeks_redness": float(cheeks_redness),
	}


def draw_regions(img: np.ndarray, rects: dict) -> np.ndarray:
	out = img.copy()
	colors = {
		"forehead": (108, 140, 255),
		"nose": (255, 134, 200),
		"cheek_left": (154, 255, 201),
		"cheek_right": (154, 255, 201),
	}
	for k, (x1, y1, x2, y2) in rects.items():
		cv2.rectangle(out, (x1, y1), (x2, y2), colors.get(k, (200, 200, 200)), 2, lineType=cv2.LINE_AA)
		cv2.putText(out, k.replace("_", " ").title(), (x1, max(y1 - 6, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colors.get(k, (200, 200, 200)), 1, cv2.LINE_AA)
	return out


st.markdown('<div class="main-card">', unsafe_allow_html=True)

st.markdown('<div class="h1">Skin Type AI</div>', unsafe_allow_html=True)
st.markdown('<div class="subtle">Scan your face, estimate skin type, and get personalized tips. Works best in soft, even lighting.</div>', unsafe_allow_html=True)
st.markdown('<span class="badge">alpha</span>', unsafe_allow_html=True)

col_left, col_right = st.columns([1.2, 1])

with col_left:
	upload = st.file_uploader("Upload a selfie", type=["jpg", "jpeg", "png"], help="Front-facing, good lighting, no heavy filters.")
	st.caption("or")
	cam = st.camera_input("Take a photo")

	image_bgr = None
	if cam is not None:
		image = Image.open(io.BytesIO(cam.getvalue()))
		image_bgr = to_cv2(image)
	elif upload is not None:
		image = Image.open(upload)
		image_bgr = to_cv2(image)

	if image_bgr is not None:
		h, w = image_bgr.shape[:2]
		landmarks = detect_face_landmarks(image_bgr)

		if landmarks is None:
			st.warning("No face detected. Try brighter lighting and face the camera.")
		else:
			x1, y1, x2, y2 = landmarks_bbox(landmarks, w, h)
			# Expand box slightly
			pad_x = int(0.05 * (x2 - x1))
			pad_y = int(0.08 * (y2 - y1))
			x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
			x2, y2 = min(w - 1, x2 + pad_x), min(h - 1, y2 + pad_y)

			bw, bh = x2 - x1, y2 - y1
			# Define regions as proportions of the face box
			forehead = (x1 + int(0.2 * bw), y1 + int(0.03 * bh), x1 + int(0.8 * bw), y1 + int(0.20 * bh))
			nose = (x1 + int(0.40 * bw), y1 + int(0.20 * bh), x1 + int(0.60 * bw), y1 + int(0.70 * bh))
			cheek_left = (x1 + int(0.08 * bw), y1 + int(0.40 * bh), x1 + int(0.28 * bw), y1 + int(0.70 * bh))
			cheek_right = (x1 + int(0.72 * bw), y1 + int(0.40 * bh), x1 + int(0.92 * bw), y1 + int(0.70 * bh))

			rects = {
				"forehead": forehead,
				"nose": nose,
				"cheek_left": cheek_left,
				"cheek_right": cheek_right,
			}

			regions = {k: crop_region(image_bgr, v) for k, v in rects.items()}
			metrics = {k: compute_metrics(v) for k, v in regions.items()}
			label, summary = classify_skin(metrics)

			annot = draw_regions(image_bgr, rects)
			st.image(to_pil(annot), caption="Detected regions", use_column_width=True)

			st.markdown("<hr class='sep' />", unsafe_allow_html=True)

			st.subheader(f"Detected skin type: {label.title()}")
			st.caption("Heuristic analysis. Not medical advice.")

			with st.expander("View metrics"):
				c1, c2, c3 = st.columns(3)
				c1.metric("T-zone oil index", f"{summary['t_zone_oil']:.2f}")
				c2.metric("Cheeks oil index", f"{summary['cheeks_oil']:.2f}")
				c3.metric("T vs Cheeks Δ", f"{summary['oil_diff']:.2f}")
				c1, c2 = st.columns(2)
				c1.metric("Avg texture", f"{summary['avg_texture']:.2f}")
				c2.metric("Cheeks redness", f"{summary['cheeks_redness']:.2f}")

			st.markdown("<hr class='sep' />", unsafe_allow_html=True)

			# Tips
			tips = SKIN_TIPS.get(label, {"title": "General Care", "bullets": []})
			st.markdown(f"### {tips['title']} Tips")
			for tip in tips.get("bullets", []):
				st.markdown(f"- {tip}")

with col_right:
	st.markdown("### Guidance")
	st.write(
		"""
		- Use even, indirect lighting to reduce glare and shadows.
		- Keep your face centered and remove glasses if possible.
		- Wipe the camera lens for a clearer image.
		- Results are heuristic; consult a professional for concerns.
		"""
	)

st.markdown('</div>', unsafe_allow_html=True)

