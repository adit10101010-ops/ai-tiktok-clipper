import os
import glob
import json
import math
import shutil
import textwrap
import subprocess
import requests
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

GROQ_API_KEY = os.environ["GROQ_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
VIDEO_URL = os.environ["VIDEO_URL"].strip()
NUM_CLIPS = int(os.environ.get("NUM_CLIPS", "3"))
CLIP_DURATION = os.environ.get("CLIP_DURATION", "60-90 detik").strip()

os.makedirs("work", exist_ok=True)
os.makedirs("output", exist_ok=True)

def run_cmd(cmd):
    subprocess.run(cmd, check=True)

def get_video_resolution(path):
    if not os.path.exists(path):
        return 0, 0
    cap = cv2.VideoCapture(path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h

def get_video_duration_sec(path):
    if not os.path.exists(path):
        return 0.0
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return frames / fps if fps > 0 else 0.0

def cleanup_source_temp():
    for f in glob.glob("work/source.mp4*"):
        try:
            os.remove(f)
        except OSError:
            pass

def download_video():
    print("1. Mengunduh video sumber kualitas Full HD (target 1080p)...")
    if "drive.google.com" in VIDEO_URL:
        run_cmd(["gdown", "--fuzzy", VIDEO_URL, "-O", "work/source.mp4"])
    else:
        clean_url = VIDEO_URL.split("?si=")[0].split("&si=")[0]
        fmt = (
            "bestvideo[height=1080]+bestaudio/"
            "bestvideo[height>=1080]+bestaudio/"
            "bv*[height>=720][height<=1080]+ba/"
            "bv*[height<=1080]+ba/b[height>=720]/b"
        )
        has_cookies = os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 50

        strategies = []
        if has_cookies:
            strategies.append(("Cookies + WebSafari/TV", ["youtube:player_client=web_safari,tv,web"], True))
            strategies.append(("Cookies + AndroidVR/MWeb", ["youtube:player_client=android_vr,mweb"], True))
        strategies.append(("Tanpa Cookies + WebSafari/TV", ["youtube:player_client=web_safari,tv"], False))
        strategies.append(("Tanpa Cookies + AndroidVR/MWeb", ["youtube:player_client=android_vr,mweb,tv"], False))
        strategies.append(("Tanpa Cookies + iOS/Web", ["youtube:player_client=ios,web"], False))
        strategies.append(("Tanpa Cookies + Default Client", [], False))

        best_h = 0
        last_err = None

        for label, ext_args, use_cookies in strategies:
            print(f"Mencoba jalur unduhan: {label}...")
            cleanup_source_temp()
            cmd = [
                "yt-dlp",
                "--no-playlist",
                "--retries", "3",
                "--fragment-retries", "3",
                "--remote-components", "ejs:github",
                "-S", "res:1080,br",
                "-f", fmt,
                "--merge-output-format", "mp4",
                "-o", "work/source.mp4",
            ]
            for arg in ext_args:
                cmd.extend(["--extractor-args", arg])
            if use_cookies:
                cmd.extend(["--cookies", "cookies.txt"])
            cmd.append(clean_url)

            try:
                run_cmd(cmd)
                w, h = get_video_resolution("work/source.mp4")
                print(f"Hasil [{label}]: {w}x{h}")
                if h >= 1080:
                    best_h = h
                    if os.path.exists("work/source_best.mp4"):
                        os.remove("work/source_best.mp4")
                    break
                elif h > best_h:
                    best_h = h
                    if os.path.exists("work/source_best.mp4"):
                        os.remove("work/source_best.mp4")
                    shutil.move("work/source.mp4", "work/source_best.mp4")
            except Exception as e:
                print(f"Jalur [{label}] dilewati ({e}).")
                last_err = e

        if not os.path.exists("work/source.mp4") and os.path.exists("work/source_best.mp4"):
            shutil.move("work/source_best.mp4", "work/source.mp4")

        if not os.path.exists("work/source.mp4"):
            raise RuntimeError(
                f"Semua jalur unduhan YouTube gagal. Jika video dibatasi usia/login, perbarui secret YOUTUBE_COOKIES di GitHub. Detail: {last_err}"
            )

    w, h = get_video_resolution("work/source.mp4")
    print(f"Resolusi final video sumber: {w}x{h}")

    run_cmd([
        "ffmpeg", "-y", "-i", "work/source.mp4",
        "-vn", "-ar", "16000", "-ac", "1", "-b:a", "32k",
        "work/audio.mp3"
    ])

def transcribe_audio():
    print("2. Membuat transkrip presisi per kata dengan Groq Whisper...")
    with open("work/audio.mp3", "rb") as f:
        res = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            files={"file": ("audio.mp3", f, "audio/mpeg")},
            data={
                "model": "whisper-large-v3",
                "language": "id",
                "response_format": "verbose_json",
                "timestamp_granularities[]": ["word", "segment"]
            },
            timeout=300
        )
    res.raise_for_status()
    data = res.json()
    with open("work/transcript.json", "w", encoding="utf-8") as out:
        json.dump(data, out, ensure_ascii=False, indent=2)
    return data

def get_candidate_gemini_models():
    res = requests.get(
        f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}",
        timeout=30
    )
    res.raise_for_status()
    excluded = [
        "embedding", "aqa", "imagen", "veo", "tts", "audio",
        "image", "robotics", "computer-use", "customtools",
        "omni", "deep-research"
    ]
    available = [
        m["name"] for m in res.json().get("models", [])
        if "generateContent" in m.get("supportedGenerationMethods", [])
        and "gemini" in m["name"].lower()
        and not any(x in m["name"].lower() for x in excluded)
    ]

    stable_flash = sorted(
        [m for m in available if "flash" in m.lower() and "preview" not in m.lower() and "exp" not in m.lower()],
        reverse=True
    )
    preview_flash = sorted(
        [m for m in available if "flash" in m.lower() and m not in stable_flash],
        reverse=True
    )
    others = sorted([m for m in available if m not in stable_flash and m not in preview_flash], reverse=True)

    ordered = []
    for m in stable_flash + preview_flash + others:
        if m not in ordered:
            ordered.append(m)
    return ordered[:6]

def curate_viral_clips(transcript_data):
    print(f"3. Menganalisis momen paling viral + cuplikan pembuka (target {CLIP_DURATION}) dengan Gemini AI...")
    segments = transcript_data.get("segments", [])
    compact_transcript = "\n".join(
        [f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text'].strip()}" for s in segments]
    )

    prompt = f"""
Kamu adalah creative director & editor viral TikTok Indonesia (niche podcast, mindset, bisnis, berita).
Analisis transkrip video berikut dan pilih {NUM_CLIPS} potongan paling berpotensi FYP (kontroversial, tamparan realitas, fakta mengejutkan, atau perdebatan tajam).

Aturan ketat:
1. Durasi tiap klip utama wajib berada di kisaran {CLIP_DURATION}, dimulai tepat pada kalimat pembuka yang kuat dan ditutup tuntas pada akhir argumen/pembahasan.
2. 'teaser_start' & 'teaser_end': wajib pilih 1 cuplikan highlight pembuka (cold open) berdurasi 3.5 sampai 5 detik berisi kalimat klimaks/punchline paling menohok yang diambil dari BAGIAN TENGAH ATAU AKHIR klip tersebut (minimal 8 detik setelah 'start' dan minimal 1 detik sebelum 'end'). Cuplikan ini akan diputar di paling awal sebelum klip lengkap dimulai.
3. 'hook_badge': label kategori singkat 2 KATA HURUF KAPITAL (contoh: "TAMPARAN KERAS", "FAKTA TERSEMBUNYI", "WAJIB TAHU", "MINDSET MAHAL").
4. 'hook_title': judul pemicu rasa penasaran/emosi 5 sampai 8 KATA HURUF KAPITAL. Hindari kalimat datar/klise; gunakan pola kontras atau pertanyaan menohok (contoh: "PANTAS HIDUPMU STAGNAN TERUS KALAU CIRCLE-NYA BEGINI").
5. 'highlight_words': daftar 2 sampai 3 kata kunci paling kuat dari 'hook_title' (HURUF KAPITAL persis seperti di hook_title) untuk diwarnai kuning neon.
6. 'caption': caption TikTok yang memancing komentar + 5 hashtag relevan.

Keluarkan HANYA JSON valid dengan struktur:
{{
  "clips": [
    {{
      "start": 120.5,
      "end": 205.0,
      "teaser_start": 178.2,
      "teaser_end": 182.6,
      "viral_score": 94,
      "hook_badge": "TAMPARAN KERAS",
      "hook_title": "PANTAS HIDUPMU STAGNAN TERUS KALAU CIRCLE-NYA BEGINI",
      "highlight_words": ["STAGNAN", "TERUS", "CIRCLE-NYA"],
      "caption": "Setuju atau nggak sama pernyataan ini? Tulis pendapat kalian di bawah! #podcastindonesia #mindset #fyp",
      "reason": "Alasan singkat kenapa segmen ini berpotensi viral"
    }}
  ]
}}

Transkrip:
{compact_transcript[:95000]}
"""
    candidates = get_candidate_gemini_models()
    last_error = None

    for model_name in candidates:
        print(f"Mencoba model Gemini: {model_name}")
        url = f"https://generativelanguage.googleapis.com/v1beta/{model_name}:generateContent?key={GEMINI_API_KEY}"
        res = requests.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.5}
            },
            timeout=120
        )
        if res.status_code in (404, 429, 503):
            print(f"Model {model_name} dilewati (status {res.status_code}), lanjut ke cadangan...")
            last_error = f"{res.status_code}: {res.text[:200]}"
            continue
        res.raise_for_status()
        raw_text = res.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        if raw_text.startswith("```"):
            raw_text = raw_text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        parsed = json.loads(raw_text)
        return parsed if isinstance(parsed, list) else parsed["clips"]

    raise RuntimeError(f"Semua kandidat model Gemini gagal diakses. Error terakhir: {last_error}")

def get_bold_font_path():
    candidates = [
        "Poppins-ExtraBold.ttf",
        "work/Poppins-ExtraBold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    ]
    for p in candidates:
        if os.path.exists(p) and os.path.getsize(p) > 10000:
            return p
    try:
        r = requests.get(
            "https://raw.githubusercontent.com/google/fonts/main/ofl/poppins/Poppins-ExtraBold.ttf",
            timeout=20
        )
        if r.ok and len(r.content) > 10000:
            with open("work/Poppins-ExtraBold.ttf", "wb") as f:
                f.write(r.content)
            return "work/Poppins-ExtraBold.ttf"
    except Exception:
        pass
    return "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

def create_hook_banner_png(hook_title, hook_badge, highlight_words, out_png_path):
    W, H = 1080, 390
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_path = get_bold_font_path()
    try:
        font_badge = ImageFont.truetype(font_path, 24)
        font_title = ImageFont.truetype(font_path, 44)
    except Exception:
        font_badge = ImageFont.load_default()
        font_title = ImageFont.load_default()

    badge_text = (hook_badge or "PODCAST HIGHLIGHT").upper().strip()
    title_text = (hook_title or "").upper().strip()
    hl_set = {w.upper().strip(".,!?\"'") for w in (highlight_words or [])}

    lines = textwrap.wrap(title_text, width=25)[:3] or ["SIMAK PENJELASAN INI"]
    line_height = 56
    box_pad_x = 40
    box_pad_y = 26

    max_w = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font_title)
        max_w = max(max_w, bbox[2] - bbox[0])

    card_w = min(W - 96, max(520, max_w + box_pad_x * 2))
    card_h = len(lines) * line_height + box_pad_y * 2 + 8
    card_x1 = (W - card_w) // 2
    card_y1 = 44
    card_x2 = card_x1 + card_w
    card_y2 = card_y1 + card_h

    draw.rounded_rectangle(
        [card_x1 + 5, card_y1 + 8, card_x2 + 5, card_y2 + 8],
        radius=24,
        fill=(0, 0, 0, 175)
    )
    draw.rounded_rectangle(
        [card_x1, card_y1, card_x2, card_y2],
        radius=24,
        fill=(11, 17, 32, 232),
        outline=(250, 204, 21, 255),
        width=4
    )

    b_bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
    b_w = (b_bbox[2] - b_bbox[0]) + 42
    b_h = 40
    b_x1 = (W - b_w) // 2
    b_y1 = card_y1 - 20
    draw.rounded_rectangle(
        [b_x1, b_y1, b_x1 + b_w, b_y1 + b_h],
        radius=20,
        fill=(220, 38, 38, 255)
    )
    draw.text(
        (b_x1 + 21, b_y1 + 6),
        badge_text,
        font=font_badge,
        fill=(255, 255, 255, 255)
    )

    curr_y = card_y1 + box_pad_y + 10
    for line in lines:
        words = line.split(" ")
        space_w = draw.textbbox((0, 0), " ", font=font_title)[2]
        word_widths = [draw.textbbox((0, 0), w, font=font_title)[2] for w in words]
        total_line_w = sum(word_widths) + space_w * (len(words) - 1)
        curr_x = (W - total_line_w) // 2

        for w, w_width in zip(words, word_widths):
            clean_w = w.strip(".,!?\"'")
            is_hl = clean_w in hl_set
            color = (250, 204, 21, 255) if is_hl else (255, 255, 255, 255)
            draw.text((curr_x + 2, curr_y + 2), w, font=font_title, fill=(0, 0, 0, 220))
            draw.text((curr_x, curr_y), w, font=font_title, fill=color)
            curr_x += w_width + space_w
        curr_y += line_height

    img.save(out_png_path)
    return out_png_path

def find_custom_logo():
    for path in ["logo.png", "logo.jpg", "logo.jpeg", "logo.webp", "assets/logo.png", "assets/logo.jpg"]:
        if os.path.exists(path) and os.path.getsize(path) > 500:
            return path
    return None

def build_transition_clip(hook_badge, out_trans_mp4):
    """Membuat jeda transisi grafis/logo animasi 0.90 detik + efek suara whoosh & bass drop."""
    W, H = 1080, 1920
    fps = 30
    total_frames = 27  # 0.90 detik
    frames_dir = "work/trans_frames"
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir, exist_ok=True)

    font_path = get_bold_font_path()
    try:
        font_main = ImageFont.truetype(font_path, 48)
        font_sub = ImageFont.truetype(font_path, 26)
    except Exception:
        font_main = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    logo_path = find_custom_logo()
    logo_img = None
    if logo_path:
        try:
            raw_logo = Image.open(logo_path).convert("RGBA")
            raw_logo.thumbnail((250, 250), Image.Resampling.LANCZOS)
            logo_img = raw_logo
        except Exception:
            logo_img = None

    badge_txt = (hook_badge or "PODCAST HIGHLIGHT").upper().strip()

    for f_idx in range(total_frames):
        progress = f_idx / float(total_frames - 1)
        ease = 1.0 - ((1.0 - progress) ** 3)

        frame = Image.new("RGBA", (W, H), (7, 11, 20, 255))
        draw = ImageDraw.Draw(frame)

        # Kilatan cahaya diagonal bergerak (light sweep)
        sweep_x = int(-400 + progress * (W + 800))
        draw.polygon(
            [(sweep_x, 0), (sweep_x + 220, 0), (sweep_x - 160, H), (sweep_x - 380, H)],
            fill=(250, 204, 21, 22)
        )

        # Garis aksen horizontal atas & bawah yang melebar dari tengah
        bar_half = int(420 * ease)
        cy = H // 2
        draw.rectangle([W // 2 - bar_half, cy - 235, W // 2 + bar_half, cy - 229], fill=(250, 204, 21, 220))
        draw.rectangle([W // 2 - bar_half, cy + 229, W // 2 + bar_half, cy + 235], fill=(250, 204, 21, 220))

        # Cincin pulse di belakang ikon/logo
        ring_r = int(135 + 32 * ease)
        ring_alpha = max(30, int(190 * (1.0 - progress * 0.65)))
        draw.ellipse(
            [W // 2 - ring_r, cy - 55 - ring_r, W // 2 + ring_r, cy - 55 + ring_r],
            outline=(250, 204, 21, ring_alpha),
            width=4
        )

        if logo_img is not None:
            scale = 0.86 + 0.14 * ease
            lw = max(1, int(logo_img.width * scale))
            lh = max(1, int(logo_img.height * scale))
            resized_logo = logo_img.resize((lw, lh), Image.Resampling.LANCZOS)
            frame.alpha_composite(resized_logo, (W // 2 - lw // 2, cy - 60 - lh // 2))
        else:
            # Ikon tombol Play di dalam lingkaran emas
            btn_r = int(78 * (0.85 + 0.15 * ease))
            draw.ellipse(
                [W // 2 - btn_r, cy - 65 - btn_r, W // 2 + btn_r, cy - 65 + btn_r],
                fill=(220, 38, 38, 255),
                outline=(250, 204, 21, 255),
                width=5
            )
            tri_s = int(32 * (0.85 + 0.15 * ease))
            tri_pts = [
                (W // 2 - tri_s // 2 + 6, cy - 65 - tri_s),
                (W // 2 - tri_s // 2 + 6, cy - 65 + tri_s),
                (W // 2 + tri_s + 4, cy - 65),
            ]
            draw.polygon(tri_pts, fill=(255, 255, 255, 255))

        # Teks utama "SIMAK SELENGKAPNYA"
        main_txt = "SIMAK SELENGKAPNYA"
        m_bbox = draw.textbbox((0, 0), main_txt, font=font_main)
        m_w = m_bbox[2] - m_bbox[0]
        draw.text(((W - m_w) // 2, cy + 68), main_txt, font=font_main, fill=(255, 255, 255, 255))

        # Sub-label kategori
        sub_txt = f"• {badge_txt} •"
        s_bbox = draw.textbbox((0, 0), sub_txt, font=font_sub)
        s_w = s_bbox[2] - s_bbox[0]
        draw.text(((W - s_w) // 2, cy + 136), sub_txt, font=font_sub, fill=(250, 204, 21, 255))

        # Fade flash di awal (3 frame) dan akhir (3 frame)
        final_rgb = frame.convert("RGB")
        if f_idx < 3:
            alpha = 1.0 - (f_idx / 3.0) * 0.65
            flash = Image.new("RGB", (W, H), (255, 255, 255))
            final_rgb = Image.blend(final_rgb, flash, alpha * 0.45)
        elif f_idx >= total_frames - 3:
            alpha = ((f_idx - (total_frames - 3)) + 1) / 3.0
            dark = Image.new("RGB", (W, H), (0, 0, 0))
            final_rgb = Image.blend(final_rgb, dark, alpha * 0.65)

        final_rgb.save(f"{frames_dir}/f_{f_idx:03d}.png")

    # Sintesis suara Whoosh + Sub-Bass Drop 0.90 detik via FFmpeg
    afc = (
        "anoisesrc=d=0.90:c=pink:r=44100:a=0.45,"
        "bandpass=f=950:w=750,"
        "afade=t=in:st=0:d=0.18,afade=t=out:st=0.42:d=0.48[whoosh];"
        "aevalsrc='0.55*sin(2*PI*(115-72*t)*t)*exp(-4.2*t)':s=44100:d=0.90[bass];"
        "[whoosh][bass]amix=inputs=2:duration=first:normalize=0,"
        "pan=stereo|c0=c0|c1=c0[outa]"
    )
    run_cmd([
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", f"{frames_dir}/f_%03d.png",
        "-filter_complex", afc,
        "-map", "0:v", "-map", "[outa]",
        "-r", str(fps),
        "-video_track_timescale", "15360",
        "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", "0.90",
        out_trans_mp4
    ])
    shutil.rmtree(frames_dir, ignore_errors=True)
    return out_trans_mp4

def load_dnn_face_detector():
    if not hasattr(cv2, "dnn"):
        return None
    proto_path = "work/deploy.prototxt"
    model_path = "work/res10_300x300_ssd_iter_140000.caffemodel"
    proto_url = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
    model_url = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"

    try:
        if not os.path.exists(proto_path):
            r = requests.get(proto_url, timeout=30)
            r.raise_for_status()
            with open(proto_path, "wb") as f:
                f.write(r.content)
        if not os.path.exists(model_path):
            r = requests.get(model_url, timeout=60)
            r.raise_for_status()
            with open(model_path, "wb") as f:
                f.write(r.content)
        return cv2.dnn.readNetFromCaffe(proto_path, model_path)
    except Exception as e:
        print(f"DNN face detector dilewati ({e}), beralih ke pelacak gerak pembicara.")
        return None

def detect_faces_dnn(net, frame, width, height):
    blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()
    faces = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < 0.55:
            continue
        box = detections[0, 0, i, 3:7] * np.array([width, height, width, height])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        w, h = x2 - x1, y2 - y1
        center_y = y1 + h * 0.5
        if w > width * 0.03 and h > height * 0.06 and (height * 0.06) < center_y < (height * 0.68):
            faces.append((x1, y1, w, h))
    return faces

def detect_active_speaker_expression(video_path, start_s, end_s):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    crop_w = (int(height * 9 / 16) // 2) * 2
    duration = end_s - start_s

    if crop_w >= width:
        cap.release()
        return "0", width, width, height

    dnn_net = load_dnn_face_detector()
    step = 0.4
    samples = []
    last_center = width // 2
    t = start_s

    while t < end_s:
