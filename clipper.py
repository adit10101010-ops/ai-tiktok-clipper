import os
import glob
import json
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
ENABLE_TRANSITION = os.environ.get("ENABLE_TRANSITION", "false").strip().lower() in ("1", "true", "yes", "ya")
SHOW_HOOK_BANNER = os.environ.get("SHOW_HOOK_BANNER", "true").strip().lower() in ("1", "true", "yes", "ya")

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
    print("1. Mengunduh video sumber kualitas tinggi (hingga 1440p/1080p agar crop 9:16 tetap tajam & unduhan cepat)...")
    if "drive.google.com" in VIDEO_URL:
        run_cmd(["gdown", "--fuzzy", VIDEO_URL, "-O", "work/source.mp4"])
    else:
        clean_url = VIDEO_URL.split("?si=")[0].split("&si=")[0]
        fmt = (
            "bestvideo[height<=1440]+bestaudio/"
            "bestvideo[height<=1080]+bestaudio/"
            "bestvideo+bestaudio/"
            "bv*+ba/b"
        )
        has_cookies = os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 50

        strategies = []
        if has_cookies:
            strategies.append(("Cookies + Default Client (EJS)", [], True))
            strategies.append(("Cookies + AndroidVR/TV", ["youtube:player_client=android_vr,tv"], True))
            strategies.append(("Cookies + Web/MWeb", ["youtube:player_client=web,mweb"], True))
        strategies.append(("Default Client (EJS)", [], False))
        strategies.append(("AndroidVR + TV", ["youtube:player_client=android_vr,tv"], False))
        strategies.append(("TV + Web", ["youtube:player_client=tv,web"], False))
        strategies.append(("iOS + MWeb", ["youtube:player_client=ios,mweb"], False))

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
                "-S", "res:1440,vbr,abr",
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
Kamu adalah creative director & editor viral TikTok Indonesia (niche podcast, relasi, pertemanan, keluarga, mindset, bisnis).
Analisis transkrip video berikut dan pilih {NUM_CLIPS} potongan paling berpotensi FYP (kontroversial, tamparan realitas, fakta mengejutkan, atau perdebatan tajam).

Aturan ketat:
1. Durasi tiap klip utama wajib berada di kisaran {CLIP_DURATION}, dimulai tepat pada kalimat pembuka yang kuat dan ditutup tuntas pada akhir argumen/pembahasan.
2. 'teaser_start' & 'teaser_end': wajib pilih 1 cuplikan highlight pembuka (cold open) berdurasi 3.5 sampai 5 detik berisi kalimat klimaks/punchline paling menohok yang diambil dari BAGIAN TENGAH ATAU AKHIR klip tersebut (minimal 8 detik setelah 'start' dan minimal 1 detik sebelum 'end'). Cuplikan ini akan diputar di paling awal sebelum klip lengkap dimulai.
3. 'hook_badge': label kategori singkat 2 kata (contoh: "Tamparan Keras", "Fakta Tersembunyi", "Dilema Nyata", "Realita Pahit").
4. 'hook_title': judul pemicu rasa penasaran 4 sampai 7 kata (singkat, tajam, gaya kalimat natural seperti editor podcast modern; hindari "coba tonton sampai habis").
5. 'highlight_words': daftar 2 kata kunci paling kuat dari kalimat untuk diberi penekanan warna emas/kuning.
6. 'caption': caption TikTok yang memancing komentar spesifik (misalnya memilih dua kubu atau menuliskan opini/pengalaman singkat) + 4 sampai 5 hashtag relevan.

Keluarkan HANYA JSON valid dengan struktur:
{{
  "clips": [
    {{
      "start": 120.5,
      "end": 205.0,
      "teaser_start": 178.2,
      "teaser_end": 182.6,
      "viral_score": 94,
      "hook_badge": "Tamparan Keras",
      "hook_title": "temanmu ya pasangan hidupmu sendiri",
      "highlight_words": ["pasangan", "hidupmu"],
      "caption": "Kalau circle mulai menyempit, menurut kalian mana yang paling bertahan? Tulis pendapat kalian di bawah! #podcastindonesia #relasi #obrolan #fyp",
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
    """
    Membuat kartu judul pembuka ala referensi (badge merah di atas + kotak gelap berbingkai emas + teks kapital tegas)
    untuk ditampilkan pada beberapa detik awal klip.
    """
    W, H = 1080, 420
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_path = get_bold_font_path()
    try:
        font_badge = ImageFont.truetype(font_path, 22)
        font_title = ImageFont.truetype(font_path, 42)
    except Exception:
        font_badge = ImageFont.load_default()
        font_title = ImageFont.load_default()

    badge_text = (hook_badge or "MINDSET MAHAL").strip().upper()
    title_text = (hook_title or "").strip().upper()
    hl_set = {w.lower().strip(".,!?\"'") for w in (highlight_words or [])}

    lines = textwrap.wrap(title_text, width=25)[:3] or ["SIMAK PENJELASAN INI"]
    line_height = 54
    box_pad_x = 38
    box_pad_y = 26

    max_w = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font_title)
        max_w = max(max_w, bbox[2] - bbox[0])

    card_w = min(W - 110, max(540, max_w + box_pad_x * 2))
    card_h = len(lines) * line_height + box_pad_y * 2 + 12
    card_x1 = (W - card_w) // 2
    card_y1 = 56
    card_x2 = card_x1 + card_w
    card_y2 = card_y1 + card_h

    draw.rounded_rectangle(
        [card_x1, card_y1, card_x2, card_y2],
        radius=22,
        fill=(11, 20, 40, 232),
        outline=(250, 204, 21, 230),
        width=3
    )

    b_bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
    b_w = (b_bbox[2] - b_bbox[0]) + 34
    b_h = 34
    b_x1 = (W - b_w) // 2
    b_y1 = card_y1 - (b_h // 2)
    draw.rounded_rectangle([b_x1, b_y1, b_x1 + b_w, b_y1 + b_h], radius=10, fill=(220, 38, 38, 255))
    b_txt_w = b_bbox[2] - b_bbox[0]
    b_txt_h = b_bbox[3] - b_bbox[1]
    draw.text(
        ((W - b_txt_w) // 2, b_y1 + (b_h - b_txt_h) // 2 - 2),
        badge_text,
        font=font_badge,
        fill=(255, 255, 255, 255)
    )

    curr_y = card_y1 + box_pad_y + 12
    space_w = draw.textbbox((0, 0), " ", font=font_title)[2]
    for line in lines:
        words = line.split(" ")
        word_widths = [draw.textbbox((0, 0), w, font=font_title)[2] for w in words]
        total_line_w = sum(word_widths) + space_w * (len(words) - 1)
        curr_x = (W - total_line_w) // 2

        for w, w_width in zip(words, word_widths):
            is_hl = w.lower().strip(".,!?\"'") in hl_set
            color = (250, 204, 21, 255) if is_hl else (255, 255, 255, 255)
            draw.text((curr_x + 2, curr_y + 2), w, font=font_title, fill=(0, 0, 0, 190))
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
    """Membuat jeda transisi grafis/logo animasi 0.90 detik bila ENABLE_TRANSITION diaktifkan."""
    W, H = 1080, 1920
    fps = 30
    total_frames = 27
    frames_dir = "work/trans_frames"
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir, exist_ok=True)

    font_path = get_bold_font_path()
    try:
        font_main = ImageFont.truetype(font_path, 46)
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

    badge_txt = (hook_badge or "Podcast Highlight").strip()
    cy = H // 2

    for f_idx in range(total_frames):
        progress = f_idx / float(total_frames - 1)
        ease = 1.0 - ((1.0 - progress) ** 3)
        frame = Image.new("RGBA", (W, H), (7, 11, 20, 255))
        draw = ImageDraw.Draw(frame)

        if logo_img is not None:
            scale = 0.86 + 0.14 * ease
            lw = max(1, int(logo_img.width * scale))
            lh = max(1, int(logo_img.height * scale))
            resized_logo = logo_img.resize((lw, lh), Image.Resampling.LANCZOS)
            frame.alpha_composite(resized_logo, (W // 2 - lw // 2, cy - 60 - lh // 2))
        else:
            btn_r = int(78 * (0.85 + 0.15 * ease))
            draw.ellipse(
                [W // 2 - btn_r, cy - 65 - btn_r, W // 2 + btn_r, cy - 65 + btn_r],
                fill=(220, 38, 38, 255),
                outline=(250, 204, 21, 255),
                width=4
            )

        main_txt = "Simak selengkapnya"
        m_w = draw.textbbox((0, 0), main_txt, font=font_main)[2]
        draw.text(((W - m_w) // 2, cy + 68), main_txt, font=font_main, fill=(255, 255, 255, 255))

        sub_txt = f"• {badge_txt} •"
        s_w = draw.textbbox((0, 0), sub_txt, font=font_sub)[2]
        draw.text(((W - s_w) // 2, cy + 132), sub_txt, font=font_sub, fill=(250, 204, 21, 255))

        frame.convert("RGB").save(f"{frames_dir}/f_{f_idx:03d}.png")

    afc = (
        "anoisesrc=d=0.90:c=pink:r=44100:a=0.35,"
        "bandpass=f=950:w=750,"
        "afade=t=in:st=0:d=0.15,afade=t=out:st=0.45:d=0.45[whoosh];"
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
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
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
    """Mendeteksi fokus pembicara dengan potongan tegas (hard-cut antar pembicara) agar terasa seperti editan potong/cut sinematik."""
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
    step = 0.45
    samples = []
    last_center = width // 2
    t = start_s

    while t < end_s:
        frame_idx = int(t * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret1, frame1 = cap.read()
        if not ret1:
            break

        for _ in range(3):
            ret2, frame2 = cap.read()
            if not ret2:
                frame2 = frame1
                break

        gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

        faces = detect_faces_dnn(dnn_net, frame1, width, height) if dnn_net is not None else []

        if len(faces) == 1:
            x, y, w, h = faces[0]
            last_center = x + w // 2
        elif len(faces) >= 2:
            best_score = -1.0
            chosen_center = last_center
            for (x, y, w, h) in faces:
                m_y1 = y + int(h * 0.55)
                m_y2 = min(height, y + h)
                m_x1 = x + int(w * 0.20)
                m_x2 = min(width, x + int(w * 0.80))
                if m_y2 > m_y1 and m_x2 > m_x1:
                    roi1 = gray1[m_y1:m_y2, m_x1:m_x2]
                    roi2 = gray2[m_y1:m_y2, m_x1:m_x2]
                    motion = float(np.mean(cv2.absdiff(roi1, roi2)))
                else:
                    motion = 0.0
                score = motion * ((w * h) ** 0.25)
                if score > best_score:
                    best_score = score
                    chosen_center = x + w // 2
            last_center = chosen_center
        else:
            y_top, y_bot = int(height * 0.10), int(height * 0.62)
            diff_roi = cv2.absdiff(gray1[y_top:y_bot, :], gray2[y_top:y_bot, :])
            col_profile = np.mean(diff_roi, axis=0)
            kernel_w = max(15, crop_w // 2)
            smooth_profile = np.convolve(col_profile, np.ones(kernel_w) / kernel_w, mode="same")
            if float(np.max(smooth_profile)) > 2.5:
                last_center = int(np.argmax(smooth_profile))

        crop_x = max(0, min(width - crop_w, last_center - crop_w // 2))
        samples.append((round(t - start_s, 2), int(crop_x)))
        t += step

    cap.release()

    if not samples:
        return f"{(width - crop_w) // 2}", crop_w, width, height

    segments = []
    cur_start = 0.0
    cur_x = samples[0][1]
    pending_x = None
    pending_count = 0
    threshold = int(crop_w * 0.18)
    min_seg_dur = 1.0

    for rel_t, sx in samples[1:]:
        if abs(sx - cur_x) > threshold:
            if pending_x is not None and abs(sx - pending_x) <= threshold:
                pending_count += 1
            else:
                pending_x = sx
                pending_count = 1

            if pending_count >= 2:
                switch_t = round(rel_t - step, 2)
                if switch_t - cur_start >= min_seg_dur:
                    segments.append((cur_start, switch_t, cur_x))
                    cur_start = switch_t
                    cur_x = pending_x
                pending_x = None
                pending_count = 0
        else:
            pending_x = None
            pending_count = 0

    segments.append((cur_start, round(duration + 0.5, 2), cur_x))
    if len(segments) > 32:
        merged = []
        for s_t, e_t, x_v in segments:
            if merged and (e_t - s_t) < 1.8:
                prev_s, _, prev_x = merged[-1]
                merged[-1] = (prev_s, e_t, prev_x)
            else:
                merged.append((s_t, e_t, x_v))
        segments = merged[:32]
        if segments:
            segments[-1] = (segments[-1][0], round(duration + 0.5, 2), segments[-1][2])
    print(f"Pergerakan kamera terdeteksi ({len(segments)} potongan cut fokus pembicara).")

    if len(segments) == 1:
        x_expr = str(segments[0][2])
    else:
        terms = []
        for idx, (s_t, e_t, x_val) in enumerate(segments):
            op = "lte" if idx == len(segments) - 1 else "lt"
            terms.append(f"gte(t,{s_t:.2f})*{op}(t,{e_t:.2f})*{x_val}")
        x_expr = "+".join(terms)

    return x_expr, crop_w, width, height


def format_ass_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def build_ass_subtitle(words, start_s, end_s, ass_path, highlight_words=None):
    """
    Teks dinamis 1-2 kata per kemunculan dengan posisi (\\pos), ukuran, dan aksen warna yang berpindah-pindah
    agar terasa lebih hidup seperti editan podcast modern dan tidak monoton di satu titik.
    """
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,Poppins ExtraBold,58,&H00FFFFFF,&H00FFFFFF,&H00090D16,&H40000000,-1,0,0,0,100,100,0,0,1,3.2,1.5,5,60,60,80,1
Style: Accent,Poppins ExtraBold,66,&H001CE6FF,&H001CE6FF,&H00090D16,&H50000000,-1,0,0,0,108,108,0,0,1,3.8,2,5,60,60,80,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    duration = end_s - start_s
    events = []
    hl_set = {w.lower().strip(".,!?\"'") for w in (highlight_words or [])}

    pos_slots = [
        (540, 1430),
        (410, 1340),
        (670, 1380),
        (540, 1260),
        (440, 1480),
        (640, 1290),
        (540, 1520),
        (470, 1210),
    ]

    clip_words = [w for w in words if w["end"] >= start_s and w["start"] <= end_s and w["word"].strip()]
    idx_group = 0
    i = 0
    while i < len(clip_words):
        w1 = clip_words[i]
        t1_clean = w1["word"].strip().lower()
        s1_clean = t1_clean.strip(".,!?\"'")

        take_two = False
        if i + 1 < len(clip_words):
            w2 = clip_words[i + 1]
            t2_clean = w2["word"].strip().lower()
            s2_clean = t2_clean.strip(".,!?\"'")
            gap = max(0.0, w2["start"] - w1["end"])
            if len(s1_clean) <= 6 and len(s2_clean) <= 7 and gap <= 0.35 and (s1_clean not in hl_set or s2_clean not in hl_set):
                take_two = True

        if take_two:
            w2 = clip_words[i + 1]
            w_start = max(0.0, w1["start"] - start_s)
            w_end = min(duration, w2["end"] - start_s)
            raw_tokens = [(t1_clean, s1_clean), (t2_clean, s2_clean)]
            i += 2
        else:
            w_start = max(0.0, w1["start"] - start_s)
            w_end = min(duration, w1["end"] - start_s)
            raw_tokens = [(t1_clean, s1_clean)]
            i += 1

        if w_end - w_start < 0.28:
            w_end = min(duration, w_start + 0.32)
        if w_end - w_start > 1.8:
            w_start = max(0.0, w_end - 1.4)
        if w_end <= w_start:
            continue

        px, py = pos_slots[idx_group % len(pos_slots)]
        px += ((idx_group * 29) % 41) - 20
        py += ((idx_group * 19) % 31) - 15
        px = max(260, min(820, px))
        py = max(1120, min(1620, py))

        has_accent = any(st in hl_set for _, st in raw_tokens)
        parts = []
        for tok, st in raw_tokens:
            if st in hl_set:
                parts.append(r"{\c&H001CE6FF&\fscx112\fscy112}" + tok + r"{\c&H00FFFFFF&\fscx100\fscy100}")
            else:
                parts.append(tok)

        style_name = "Accent" if has_accent else "Sub"
        text = " ".join(parts)
        tags = r"{\an5\pos(" + f"{px},{py}" + r")\fad(55,45)}"
        events.append(f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(w_end)},{style_name},,0,0,0,,{tags}{text}")
        idx_group += 1

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(events))


def resolve_teaser_window(clip, start_s, end_s, words):
    duration = end_s - start_s
    if duration < 15.0:
        return None

    t_start = float(clip.get("teaser_start") or 0.0)
    t_end = float(clip.get("teaser_end") or 0.0)

    if t_start < start_s + 6.0 or t_start > end_s - 4.5:
        t_start = start_s + duration * 0.65
        t_end = min(end_s - 0.3, t_start + 4.2)

    if t_end > end_s - 0.2:
        t_end = end_s - 0.2
    if (t_end - t_start) < 3.0:
        t_start = max(start_s + 6.0, t_end - 4.2)
    elif (t_end - t_start) > 5.5:
        t_end = t_start + 4.8

    if words:
        cand_starts = [w["start"] for w in words if start_s + 5.0 <= w["start"] <= end_s - 3.5]
        if cand_starts:
            best_s = min(cand_starts, key=lambda x: abs(x - t_start))
            if abs(best_s - t_start) <= 2.0:
                t_start = best_s

        cand_ends = [w["end"] for w in words if t_start + 2.8 <= w["end"] <= min(end_s - 0.1, t_start + 5.8)]
        if cand_ends:
            best_e = min(cand_ends, key=lambda x: abs(x - t_end))
            t_end = min(end_s - 0.1, best_e + 0.12)

    if t_end - t_start < 2.5 or t_start < start_s + 4.0 or t_end > end_s:
        return None

    return round(t_start, 3), round(t_end, 3)


def render_segment_hd(source_mp4, seg_start, seg_dur, x_expr, crop_w, height, ass_file, banner_png, out_mp4, zoom_punch=False):
    max_zoom = 1.12 if zoom_punch else 1.07
    z_factor = max_zoom
    src_w = max(2, int(round(crop_w / z_factor)) // 2 * 2)
    src_h = max(2, int(round(height / z_factor)) // 2 * 2)
    dx = max(0, (crop_w - src_w) // 2)
    dy = max(0, (height - src_h) // 2)
    x_zoomed = f"({x_expr})+{dx}" if "+" in x_expr or "*" in x_expr else str(int(x_expr) + dx)

    base_chain = (
        f"[0:v]crop={src_w}:{src_h}:'{x_zoomed}':{dy},"
        f"scale=1080:1920:flags=lanczos,"
        f"setsar=1,"
        f"unsharp=5:5:0.65:3:3:0.30,"
        f"ass={ass_file}[base]"
    )

    if SHOW_HOOK_BANNER and banner_png and os.path.exists(banner_png):
        intro_dur = min(6.5, max(2.0, seg_dur * 0.35))
        fade_out_st = max(0.5, intro_dur - 0.6)
        fc = (
            f"{base_chain};"
            f"[1:v]format=rgba,fade=t=in:st=0:d=0.25:alpha=1,fade=t=out:st={fade_out_st:.2f}:d=0.60:alpha=1[banner];"
            f"[base][banner]overlay=(W-w)/2:165:enable='between(t,0,{intro_dur:.2f})':eof_action=pass[outv]"
        )
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{seg_start:.3f}",
            "-t", f"{seg_dur:.3f}",
            "-i", source_mp4,
            "-loop", "1",
            "-t", f"{intro_dur:.3f}",
            "-i", banner_png,
            "-filter_complex", fc,
            "-map", "[outv]", "-map", "0:a?",
            "-t", f"{seg_dur:.3f}",
            "-r", "30",
            "-video_track_timescale", "15360",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            out_mp4
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-ss", f"{seg_start:.3f}",
            "-t", f"{seg_dur:.3f}",
            "-i", source_mp4,
            "-filter_complex", f"{base_chain};[base]copy[outv]",
            "-map", "[outv]", "-map", "0:a?",
            "-t", f"{seg_dur:.3f}",
            "-r", "30",
            "-video_track_timescale", "15360",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            out_mp4
        ]

    run_cmd(cmd)


def render_clips(clips, transcript_data):
    print("4. Merender klip vertikal 9:16 Full HD (sorot kamera zoom/cut sinematik + teks dinamis)...")
    words = transcript_data.get("words", [])
    results_meta = []

    for idx, clip in enumerate(clips, start=1):
        start_s = float(clip["start"])
        end_s = float(clip["end"])
        duration = end_s - start_s
        hl_words = clip.get("highlight_words", [])

        teaser_mp4 = f"work/teaser_{idx}.mp4"
        trans_mp4 = f"work/trans_{idx}.mp4"
        main_mp4 = f"work/main_{idx}.mp4"
        out_mp4 = f"output/klip_{idx}.mp4"

        ass_main = f"work/sub_main_{idx}.ass"
        ass_teaser = f"work/sub_teaser_{idx}.ass"
        banner_png = f"work/banner_{idx}.png"

        if SHOW_HOOK_BANNER:
            create_hook_banner_png(
                clip.get("hook_title", ""),
                clip.get("hook_badge", "Podcast Highlight"),
                hl_words,
                banner_png
            )

        x_expr_main, crop_w, _, height = detect_active_speaker_expression("work/source.mp4", start_s, end_s)
        build_ass_subtitle(words, start_s, end_s, ass_main, highlight_words=hl_words)
        render_segment_hd(
            "work/source.mp4", start_s, duration,
            x_expr_main, crop_w, height, ass_main, banner_png, main_mp4, zoom_punch=False
        )

        actual_dur = get_video_duration_sec(main_mp4) or duration
        teaser_win = resolve_teaser_window(clip, start_s, start_s + actual_dur, words)
        attached_teaser = False

        if teaser_win is not None:
            t_start, t_end = teaser_win
            t_dur = t_end - t_start
            if t_dur >= 2.2:
                try:
                    x_expr_t, crop_w_t, _, height_t = detect_active_speaker_expression("work/source.mp4", t_start, t_end)
                    build_ass_subtitle(words, t_start, t_end, ass_teaser, highlight_words=hl_words)
                    render_segment_hd(
                        "work/source.mp4", t_start, t_dur,
                        x_expr_t, crop_w_t, height_t, ass_teaser, banner_png, teaser_mp4, zoom_punch=True
                    )

                    if ENABLE_TRANSITION:
                        build_transition_clip(clip.get("hook_badge", "Podcast Highlight"), trans_mp4)
                        concat_list = f"work/concat_{idx}.txt"
                        with open(concat_list, "w", encoding="utf-8") as cf:
                            cf.write(f"file '{os.path.abspath(teaser_mp4)}'\n")
                            cf.write(f"file '{os.path.abspath(trans_mp4)}'\n")
                            cf.write(f"file '{os.path.abspath(main_mp4)}'\n")
                        run_cmd([
                            "ffmpeg", "-y",
                            "-f", "concat", "-safe", "0",
                            "-i", concat_list,
                            "-c", "copy",
                            out_mp4
                        ])
                        for tmp in (teaser_mp4, trans_mp4, main_mp4, concat_list):
                            if os.path.exists(tmp):
                                os.remove(tmp)
                        attached_teaser = True
                        print(f"Selesai merender Full HD + Teaser ({t_dur:.1f}s) + Transisi Jeda: {out_mp4}")
                    else:
                        xfade_offset = max(0.1, round(t_dur - 0.18, 3))
                        run_cmd([
                            "ffmpeg", "-y",
                            "-i", teaser_mp4,
                            "-i", main_mp4,
                            "-filter_complex",
                            f"[0:v]settb=AVTB,fps=30[v0];"
                            f"[1:v]settb=AVTB,fps=30[v1];"
                            f"[v0][v1]xfade=transition=slideleft:duration=0.18:offset={xfade_offset},format=yuv420p[outv];"
                            f"[0:a]aresample=44100,asetpts=PTS-STARTPTS[a0];"
                            f"[1:a]aresample=44100,asetpts=PTS-STARTPTS[a1];"
                            f"[a0][a1]acrossfade=d=0.12:c1=tri:c2=tri[outa]",
                            "-map", "[outv]", "-map", "[outa]",
                            "-r", "30",
                            "-video_track_timescale", "15360",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                            out_mp4
                        ])
                        for tmp in (teaser_mp4, trans_mp4, main_mp4):
                            if os.path.exists(tmp):
                                os.remove(tmp)
                        attached_teaser = True
                        print(f"Selesai merender Full HD + Teaser ({t_dur:.1f}s) sambung mulus: {out_mp4}")
                except Exception as e:
                    print(f"Peringatan transisi/teaser ({e}), memakai video utama HD.")

        if not attached_teaser:
            shutil.move(main_mp4, out_mp4)
            print(f"Selesai merender Full HD ({actual_dur:.1f} detik): {out_mp4}")

        clip["file"] = out_mp4
        results_meta.append(clip)

    with open("output/hasil_kurasi.json", "w", encoding="utf-8") as f:
        json.dump(results_meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    download_video()
    transcript = transcribe_audio()
    clips = curate_viral_clips(transcript)
    render_clips(clips, transcript)
