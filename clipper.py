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

try:
    import mediapipe as mp
    HAS_MEDIAPIPE = True
except ImportError:
    mp = None
    HAS_MEDIAPIPE = False

GROQ_API_KEY = os.environ["GROQ_API_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
VIDEO_URL = os.environ["VIDEO_URL"].strip()
NUM_CLIPS = int(os.environ.get("NUM_CLIPS", "3"))
CLIP_DURATION = os.environ.get("CLIP_DURATION", "60-90 detik").strip()
ENABLE_TRANSITION = os.environ.get("ENABLE_TRANSITION", "false").strip().lower() in ("1", "true", "yes", "ya")
SHOW_HOOK_BANNER = os.environ.get("SHOW_HOOK_BANNER", "true").strip().lower() in ("1", "true", "yes", "ya")
WATERMARK_TEXT = os.environ.get("WATERMARK_TEXT", "@satukutipan").strip()
ENABLE_TEXT_BEHIND_SUBJECT = os.environ.get("ENABLE_TEXT_BEHIND_SUBJECT", "true").strip().lower() in ("1", "true", "yes", "ya")
ENABLE_BGM = os.environ.get("ENABLE_BGM", "true").strip().lower() in ("1", "true", "yes", "ya")
BGM_VOLUME = float(os.environ.get("BGM_VOLUME", "0.12"))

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


def download_via_cobalt(url, out_path):
    """
    Jalur cadangan menggunakan Cobalt API publik untuk menembus error 429/403 YouTube di server cloud.
    """
    endpoints = [
        "https://api.cobalt.tools/",
        "https://cobalt-api.kwiatekmiki.com/",
    ]
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    payload = {
        "url": url,
        "videoQuality": "1080",
        "downloadMode": "auto",
        "filenameStyle": "basic"
    }
    for ep in endpoints:
        try:
            print(f"Mencoba jalur cadangan Cobalt API: {ep}...")
            r = requests.post(ep, headers=headers, json=payload, timeout=30)
            if not r.ok:
                continue
            data = r.json()
            dl_url = data.get("url")
            if dl_url and data.get("status") in ("tunnel", "redirect", "stream"):
                with requests.get(dl_url, stream=True, timeout=180) as vid_r:
                    vid_r.raise_for_status()
                    with open(out_path, "wb") as f:
                        for chunk in vid_r.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                if os.path.exists(out_path) and os.path.getsize(out_path) > 100000:
                    w, h = get_video_resolution(out_path)
                    if h >= 360:
                        print(f"Berhasil unduh via Cobalt API: {w}x{h}")
                        return True
        except Exception as e:
            print(f"Cobalt API ({ep}) gagal: {e}")
    return False


def download_video():
    print("1. Mengunduh video sumber kualitas tinggi (hingga 1440p/1080p)...")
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
            print("Semua jalur yt-dlp gagal, beralih ke fallback Cobalt API...")
            if not download_via_cobalt(clean_url, "work/source.mp4"):
                raise RuntimeError(
                    f"Semua jalur unduhan YouTube (yt-dlp & Cobalt) gagal. IP server mungkin sedang dibatasi 429/403 oleh YouTube. Detail: {last_err}"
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
    print(f"3. Menganalisis momen politik/isu sosial paling viral + cuplikan pembuka (target {CLIP_DURATION}) dengan Gemini AI...")
    segments = transcript_data.get("segments", [])
    compact_transcript = "\n".join(
        [f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text'].strip()}" for s in segments]
    )

    prompt = f"""
Kamu adalah editor & kurator media independen viral di TikTok Indonesia (niche politik, isu sosial, kebijakan publik, ekonomi rakyat, hukum, dan kritik tajam dari podcast).
Analisis transkrip video berikut dan pilih {NUM_CLIPS} potongan paling berpotensi FYP dan memicu diskusi sehat.

Kriteria utama segmen yang dipilih:
- Pernyataan kritis yang menyuarakan keresahan umum (ekonomi, pajak, gaji, pendidikan, birokrasi, keadilan sosial).
- Fakta mengejutkan, data menarik, atau membongkar sudut pandang baru yang jarang disadari publik.
- Kutipan tajam dan lugas (punchline) yang berpotensi dikutip ulang atau dibagikan, bukan sekadar teriak-teriak emosional atau menyerang personal tanpa substansi.

Aturan ketat:
1. Durasi tiap klip utama wajib berada di kisaran {CLIP_DURATION}, dimulai tepat pada kalimat pembuka yang kuat dan ditutup tuntas pada akhir argumen/pembahasan.
2. 'teaser_start' & 'teaser_end': wajib pilih 1 cuplikan highlight pembuka (cold open) berdurasi 3.5 sampai 5 detik berisi kalimat klimaks/punchline paling menohok yang diambil dari BAGIAN TENGAH ATAU AKHIR klip tersebut (minimal 8 detik setelah 'start' dan minimal 1 detik sebelum 'end'). Cuplikan ini akan diputar di paling awal sebelum klip lengkap dimulai.
3. 'hook_badge': label kategori singkat 2 kata yang tegas dan editorial (contoh: "Fakta Tajam", "Kritik Publik", "Isu Terkini", "Realita Pahit", "Sudut Pandang").
4. 'hook_title': judul pemicu rasa penasaran 4 sampai 7 kata (singkat, tajam, gaya judul berita/editorial modern; hindari kalimat clickbait murahan seperti "coba tonton sampai habis").
5. 'highlight_words': daftar 2 sampai 4 kata kunci paling kuat dari kalimat untuk diberi penekanan warna merah menyala (contoh: "rakyat", "korupsi", "pajak", "keadilan").
6. 'caption': ringkasan/kesimpulan padat dan netral dari inti pernyataan dalam klip (1 sampai 2 kalimat tegas, informatif, gaya jurnalistik/editorial). DILARANG menggunakan kalimat pertanyaan atau ajakan komentar (jangan tanya "menurut kalian gimana?", "tulis di bawah", dll). Tambahkan 4 sampai 5 hashtag relevan di akhir dengan menyertakan #satukutipan.

Keluarkan HANYA JSON valid dengan struktur:
{{
  "clips": [
    {{
      "start": 120.5,
      "end": 205.0,
      "teaser_start": 178.2,
      "teaser_end": 182.6,
      "viral_score": 94,
      "hook_badge": "Kritik Publik",
      "hook_title": "masalahnya bukan kurang aturan tapi penegakan",
      "highlight_words": ["aturan", "penegakan"],
      "caption": "Banyak kebijakan terdengar ideal di atas kertas, namun sering kehilangan dampak di lapangan karena lemahnya pengawasan dan konsistensi eksekusi. #satukutipan #podcastindonesia #politik #isuterkini #kebijakanpublik",
      "reason": "Alasan singkat kenapa segmen ini berpotensi viral dan relevan secara publik"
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


def find_custom_logo():
    for path in ["logo.png", "logo.jpg", "logo.jpeg", "logo.webp", "assets/logo.png", "assets/logo.jpg"]:
        if os.path.exists(path) and os.path.getsize(path) > 500:
            return path
    return None


def create_watermark_png(out_png_path):
    """
    Membuat watermark elegan '@satukutipan' (logo kecil jika ada logo.png + teks)
    yang masuk bergeser halus setelah kartu judul menghilang.
    """
    font_path = get_bold_font_path()
    try:
        font_wm = ImageFont.truetype(font_path, 26)
    except Exception:
        font_wm = ImageFont.load_default()

    text = WATERMARK_TEXT or "@satukutipan"
    logo_path = find_custom_logo()
    logo_img = None
    if logo_path:
        try:
            raw = Image.open(logo_path).convert("RGBA")
            raw.thumbnail((36, 36), Image.Resampling.LANCZOS)
            logo_img = raw
        except Exception:
            logo_img = None

    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    d_draw = ImageDraw.Draw(dummy)
    t_bbox = d_draw.textbbox((0, 0), text, font=font_wm)
    t_w = t_bbox[2] - t_bbox[0]
    t_h = t_bbox[3] - t_bbox[1]

    pad_x = 18
    pad_y = 10
    gap = 10 if logo_img else 0
    logo_w = logo_img.width if logo_img else 0
    logo_h = logo_img.height if logo_img else 0

    W = pad_x * 2 + logo_w + gap + t_w
    H = max(logo_h, t_h) + pad_y * 2

    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle(
        [0, 0, W - 1, H - 1],
        radius=H // 2,
        fill=(11, 20, 40, 185),
        outline=(250, 204, 21, 180),
        width=2
    )

    curr_x = pad_x
    if logo_img:
        img.alpha_composite(logo_img, (curr_x, (H - logo_h) // 2))
        curr_x += logo_w + gap

    draw.text((curr_x, (H - t_h) // 2 - 2), text, font=font_wm, fill=(255, 255, 255, 235))
    img.save(out_png_path)
    return out_png_path


def create_hook_banner_png(hook_title, hook_badge, highlight_words, out_png_path):
    """
    Kartu judul pembuka (badge merah di atas + kotak gelap berbingkai emas + teks kapital tegas)
    yang tampil konsisten selama 14 detik awal klip tanpa berkedip.
    """
    W, H = 1080, 440
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_path = get_bold_font_path()
    try:
        font_badge = ImageFont.truetype(font_path, 24)
        font_title = ImageFont.truetype(font_path, 45)
    except Exception:
        font_badge = ImageFont.load_default()
        font_title = ImageFont.load_default()

    badge_text = (hook_badge or "KRITIK PUBLIK").strip().upper()
    title_text = (hook_title or "").strip().upper()
    hl_set = {w.lower().strip(".,!?\"'") for w in (highlight_words or [])}

    lines = textwrap.wrap(title_text, width=24)[:3] or ["SIMAK PENJELASAN INI"]
    line_height = 58
    box_pad_x = 42
    box_pad_y = 28

    max_w = 0
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font_title)
        max_w = max(max_w, bbox[2] - bbox[0])

    card_w = min(W - 96, max(580, max_w + box_pad_x * 2))
    card_h = len(lines) * line_height + box_pad_y * 2 + 12
    card_x1 = (W - card_w) // 2
    card_y1 = 56
    card_x2 = card_x1 + card_w
    card_y2 = card_y1 + card_h

    draw.rounded_rectangle(
        [card_x1 + 4, card_y1 + 8, card_x2 + 4, card_y2 + 8],
        radius=24,
        fill=(0, 0, 0, 140)
    )
    draw.rounded_rectangle(
        [card_x1, card_y1, card_x2, card_y2],
        radius=24,
        fill=(11, 20, 40, 238),
        outline=(250, 204, 21, 240),
        width=4
    )

    b_bbox = draw.textbbox((0, 0), badge_text, font=font_badge)
    b_w = (b_bbox[2] - b_bbox[0]) + 38
    b_h = 36
    b_x1 = (W - b_w) // 2
    b_y1 = card_y1 - (b_h // 2)
    draw.rounded_rectangle([b_x1, b_y1, b_x1 + b_w, b_y1 + b_h], radius=11, fill=(220, 38, 38, 255))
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
            draw.text((curr_x + 2, curr_y + 2), w, font=font_title, fill=(0, 0, 0, 200))
            draw.text((curr_x, curr_y), w, font=font_title, fill=color)
            curr_x += w_width + space_w
        curr_y += line_height

    img.save(out_png_path)
    return out_png_path


def apply_overlays(input_mp4, banner_png, watermark_png, out_mp4):
    """
    1. Kartu judul pembuka tampil selama 14 detik pertama (tengah atas).
    2. Setelah judul hilang, watermark '@satukutipan' muncul dengan animasi slide-in
       halus dari sisi kanan ke pojok kanan atas dan bertahan sampai akhir video.
    """
    total_dur = get_video_duration_sec(input_mp4) or 60.0
    use_banner = SHOW_HOOK_BANNER and banner_png and os.path.exists(banner_png)
    use_wm = watermark_png and os.path.exists(watermark_png)

    if use_banner and use_wm:
        banner_dur = min(14.0, max(5.0, total_dur * 0.45))
        fade_out_st = max(1.0, banner_dur - 0.65)
        wm_start = max(0.0, banner_dur - 0.25)
        slide_dur = 0.55

        target_x = "W-w-36"
        slide_x = (
            f"if(lt(t,{wm_start + slide_dur:.2f}),"
            f"W-((W-({target_x}))*pow((t-{wm_start:.2f})/{slide_dur:.2f},0.4)),"
            f"{target_x})"
        )

        fc = (
            f"[1:v]format=rgba,"
            f"fade=t=in:st=0:d=0.25:alpha=1,"
            f"fade=t=out:st={fade_out_st:.2f}:d=0.65:alpha=1[banner];"
            f"[2:v]format=rgba,"
            f"fade=t=in:st={wm_start:.2f}:d=0.35:alpha=1[wm];"
            f"[0:v][banner]overlay=(W-w)/2:145:enable='between(t,0,{banner_dur:.2f})':eof_action=pass[tmp];"
            f"[tmp][wm]overlay=x='{slide_x}':y=72:enable='gte(t,{wm_start:.2f})':shortest=1[outv]"
        )
        run_cmd([
            "ffmpeg", "-y",
            "-i", input_mp4,
            "-loop", "1", "-t", f"{banner_dur:.2f}", "-i", banner_png,
            "-loop", "1", "-i", watermark_png,
            "-filter_complex", fc,
            "-map", "[outv]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            out_mp4
        ])
    elif use_banner:
        banner_dur = min(14.0, max(5.0, total_dur * 0.45))
        fade_out_st = max(1.0, banner_dur - 0.65)
        fc = (
            f"[1:v]format=rgba,"
            f"fade=t=in:st=0:d=0.25:alpha=1,"
            f"fade=t=out:st={fade_out_st:.2f}:d=0.65:alpha=1[banner];"
            f"[0:v][banner]overlay=(W-w)/2:145:enable='between(t,0,{banner_dur:.2f})':eof_action=pass[outv]"
        )
        run_cmd([
            "ffmpeg", "-y",
            "-i", input_mp4,
            "-loop", "1", "-t", f"{banner_dur:.2f}", "-i", banner_png,
            "-filter_complex", fc,
            "-map", "[outv]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            out_mp4
        ])
    elif use_wm:
        wm_start = 0.5
        slide_dur = 0.55
        target_x = "W-w-36"
        slide_x = (
            f"if(lt(t,{wm_start + slide_dur:.2f}),"
            f"W-((W-({target_x}))*pow((t-{wm_start:.2f})/{slide_dur:.2f},0.4)),"
            f"{target_x})"
        )
        fc = (
            f"[1:v]format=rgba,fade=t=in:st={wm_start:.2f}:d=0.35:alpha=1[wm];"
            f"[0:v][wm]overlay=x='{slide_x}':y=72:enable='gte(t,{wm_start:.2f})':shortest=1[outv]"
        )
        run_cmd([
            "ffmpeg", "-y",
            "-i", input_mp4,
            "-loop", "1", "-i", watermark_png,
            "-filter_complex", fc,
            "-map", "[outv]", "-map", "0:a?",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
            "-c:a", "copy",
            out_mp4
        ])
    else:
        shutil.move(input_mp4, out_mp4)


def generate_ambient_backsound(duration_sec, out_mp3_path):
    """
    Membuat backsound dark ambient drone halus secara otomatis menggunakan FFmpeg
    (100% bebas hak cipta, stabil tanpa unduhan, dan cocok dengan nuansa moody @satukutipan).
    """
    dur = max(10.0, float(duration_sec))
    afc = (
        f"sine=frequency=55:duration={dur:.2f}[a1];"
        f"sine=frequency=82.4:duration={dur:.2f}[a2];"
        f"anoisesrc=d={dur:.2f}:c=pink:a=0.08,lowpass=f=220[n];"
        f"[a1]volume=0.25[s1];"
        f"[a2]volume=0.18[s2];"
        f"[s1][s2][n]amix=inputs=3:duration=first,lowpass=f=320[outa]"
    )
    run_cmd([
        "ffmpeg", "-y",
        "-filter_complex", afc,
        "-map", "[outa]",
        "-c:a", "libmp3lame", "-b:a", "128k",
        out_mp3_path
    ])
    return out_mp3_path


def apply_backsound(input_mp4, out_mp4):
    """
    Mencampur backsound dark ambient otomatis ke video dengan volume tipis (default 12%),
    lengkap dengan fade-in dan fade-out halus agar suara pembicara tetap dominan & jelas.
    """
    if not ENABLE_BGM:
        shutil.move(input_mp4, out_mp4)
        return

    dur = get_video_duration_sec(input_mp4) or 60.0
    bgm_path = "work/ambient_drone.mp3"
    print("   -> Membuat & mencampur backsound dark ambient otomatis (FFmpeg)...")
    generate_ambient_backsound(dur, bgm_path)

    fade_out_st = max(0.5, dur - 2.0)
    fc = (
        f"[1:a]volume={BGM_VOLUME:.2f},"
        f"afade=t=in:st=0:d=1.2,"
        f"afade=t=out:st={fade_out_st:.2f}:d=2.0[bgm];"
        f"[0:a][bgm]amix=inputs=2:duration=first:dropout_transition=2[outa]"
    )
    run_cmd([
        "ffmpeg", "-y",
        "-i", input_mp4,
        "-stream_loop", "-1", "-i", bgm_path,
        "-filter_complex", fc,
        "-map", "0:v", "-map", "[outa]",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-shortest",
        out_mp4
    ])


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


def load_face_cascades():
    cascades = []
    base = getattr(cv2.data, "haarcascades", "")
    for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
        path = os.path.join(base, name)
        if os.path.exists(path):
            clf = cv2.CascadeClassifier(path)
            if not clf.empty():
                cascades.append((name, clf))
    return cascades


def detect_faces_cascade(cascades, gray, width, height):
    faces = []
    min_side = max(48, int(min(width, height) * 0.08))
    for name, clf in cascades:
        rects = clf.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(min_side, min_side))
        for (x, y, w, h) in rects:
            cy = y + h * 0.5
            if (height * 0.08) < cy < (height * 0.65):
                faces.append((int(x), int(y), int(w), int(h)))
        if "profile" in name:
            flipped = cv2.flip(gray, 1)
            rects_f = clf.detectMultiScale(flipped, scaleFactor=1.15, minNeighbors=5, minSize=(min_side, min_side))
            for (x, y, w, h) in rects_f:
                real_x = width - (int(x) + int(w))
                cy = y + h * 0.5
                if (height * 0.08) < cy < (height * 0.65):
                    faces.append((real_x, int(y), int(w), int(h)))

    merged = []
    for (x, y, w, h) in sorted(faces, key=lambda r: r[2] * r[3], reverse=True):
        cx = x + w // 2
        if not any(abs(cx - (mx + mw // 2)) < width * 0.12 for (mx, _, mw, _) in merged):
            merged.append((x, y, w, h))
    return merged


def detect_speaker_segments(video_path, start_s, end_s):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    crop_w = (int(height * 9 / 16) // 2) * 2
    duration = end_s - start_s

    if crop_w >= width:
        cap.release()
        return [(0.0, round(duration + 0.5, 2), width // 2)], width, width, height

    cascades = load_face_cascades()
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

        faces = detect_faces_cascade(cascades, gray1, width, height) if cascades else []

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
                score = motion * ((w * h) ** 0.30)
                if score > best_score:
                    best_score = score
                    chosen_center = x + w // 2
            last_center = chosen_center
        else:
            y_top, y_bot = int(height * 0.12), int(height * 0.58)
            diff_roi = cv2.absdiff(gray1[y_top:y_bot, :], gray2[y_top:y_bot, :])
            col_profile = np.mean(diff_roi, axis=0)
            kernel_w = max(15, crop_w // 2)
            smooth_profile = np.convolve(col_profile, np.ones(kernel_w) / kernel_w, mode="same")
            if float(np.max(smooth_profile)) > 2.8:
                last_center = int(np.argmax(smooth_profile))

        clamped_center = max(crop_w // 2, min(width - crop_w // 2, int(last_center)))
        samples.append((round(t - start_s, 2), clamped_center))
        t += step

    cap.release()

    if not samples:
        return [(0.0, round(duration + 0.5, 2), width // 2)], crop_w, width, height

    segments = []
    cur_start = 0.0
    cur_cx = samples[0][1]
    pending_cx = None
    pending_count = 0
    threshold = int(crop_w * 0.22)
    min_seg_dur = 1.4

    for rel_t, scx in samples[1:]:
        if abs(scx - cur_cx) > threshold:
            if pending_cx is not None and abs(scx - pending_cx) <= threshold:
                pending_count += 1
            else:
                pending_cx = scx
                pending_count = 1

            if pending_count >= 2:
                switch_t = round(rel_t - step, 2)
                if switch_t - cur_start >= min_seg_dur:
                    segments.append((cur_start, switch_t, cur_cx))
                    cur_start = switch_t
                    cur_cx = pending_cx
                pending_cx = None
                pending_count = 0
        else:
            pending_cx = None
            pending_count = 0

    segments.append((cur_start, round(duration + 0.5, 2), cur_cx))
    if len(segments) > 28:
        merged = []
        for s_t, e_t, cx_v in segments:
            if merged and (e_t - s_t) < 2.0:
                prev_s, _, prev_cx = merged[-1]
                merged[-1] = (prev_s, e_t, prev_cx)
            else:
                merged.append((s_t, e_t, cx_v))
        segments = merged[:28]
        if segments:
            segments[-1] = (segments[-1][0], round(duration + 0.5, 2), segments[-1][2])

    print(f"Pergerakan kamera terdeteksi ({len(segments)} potongan cut + snap zoom).")
    return segments, crop_w, width, height


def format_ass_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def build_ass_subtitle(words, start_s, end_s, ass_path, highlight_words=None):
    """
    Gaya video laki-laki: lowercase bold bersih, putih untuk kata biasa,
    dan merah menyala dengan efek glow lembut untuk kata penekanan (highlight).
    Posisi aman di area dada/bawah dagu agar tidak pernah menutupi wajah pembicara.
    """
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,Poppins ExtraBold,78,&H00FFFFFF,&H00FFFFFF,&H00000000,&H60000000,-1,0,0,0,100,100,0,0,1,0.5,2.5,5,55,55,80,1
Style: RedGlow,Poppins ExtraBold,86,&H002626FF,&H002626FF,&H001C1CE6,&H00000000,-1,0,0,0,104,104,0,0,1,4.0,0,5,55,55,80,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    duration = end_s - start_s
    events = []
    hl_set = {w.lower().strip(".,!?\"'") for w in (highlight_words or [])}

    pos_slots = [
        (540, 1290),
        (380, 1340),
        (700, 1340),
        (540, 1395),
        (400, 1455),
        (680, 1455),
        (540, 1485),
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
            if len(s1_clean) <= 7 and len(s2_clean) <= 8 and gap <= 0.35:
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
        has_accent = any(st in hl_set for _, st in raw_tokens)
        text = " ".join(tok for tok, _ in raw_tokens)

        if has_accent:
            glow_tags = r"{\an5\pos(" + f"{px},{py}" + r")\bord9\blur10\1a&H99&\3c&H002626FF&\fad(45,40)}"
            main_tags = r"{\an5\pos(" + f"{px},{py}" + r")\bord0\shad2\1c&H003B3BFF&\fad(45,40)}"
            events.append(f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(w_end)},RedGlow,,0,0,0,,{glow_tags}{text}")
            events.append(f"Dialogue: 1,{format_ass_time(w_start)},{format_ass_time(w_end)},RedGlow,,0,0,0,,{main_tags}{text}")
        else:
            tags = r"{\an5\pos(" + f"{px},{py}" + r")\fad(45,40)}"
            events.append(f"Dialogue: 0,{format_ass_time(w_start)},{format_ass_time(w_end)},Sub,,0,0,0,,{tags}{text}")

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


def build_dynamic_crop_and_zoom(segments, crop_w, width, zoom_punch=False):
    """
    Teknik kamera snap zoom: langsung zoom cepat (0.18 detik) di awal potongan
    lalu diam/stay di posisi zoom tersebut hingga ganti pembicara.
    """
    z_base = 1.00
    z_target = 1.18 if zoom_punch else 1.14
    snap_dur = 0.18

    if len(segments) == 1:
        s_t, e_t, cx = segments[0]
        crop_x = max(0, min(width - crop_w, cx - crop_w // 2))
        x_expr = str(crop_x)
        z_expr = f"({z_base:.2f}+{z_target - z_base:.2f}*min(1,max(0,(t-{s_t:.2f})/{snap_dur:.2f})))"
    else:
        x_terms = []
        z_terms = []
        for idx, (s_t, e_t, cx) in enumerate(segments):
            op = "lte" if idx == len(segments) - 1 else "lt"
            cond = f"gte(t,{s_t:.2f})*{op}(t,{e_t:.2f})"
            crop_x = max(0, min(width - crop_w, cx - crop_w // 2))
            x_terms.append(f"{cond}*{crop_x}")

            seg_z_start = z_base if idx % 2 == 0 else z_target - 0.04
            seg_z_end = z_target if idx % 2 == 0 else z_target + 0.04
            z_terms.append(
                f"{cond}*({seg_z_start:.2f}+{seg_z_end - seg_z_start:.2f}*min(1,max(0,(t-{s_t:.2f})/{snap_dur:.2f})))"
            )
        x_expr = "+".join(x_terms)
        z_expr = f"max({z_base:.2f},{'+'.join(z_terms)})"

    return x_expr, z_expr


def generate_person_mask_video(bg_mp4, mask_mp4):
    """
    Membuat video masker hitam-putih (putih = subjek pembicara, hitam = latar belakang)
    menggunakan MediaPipe SelfieSegmentation pada resolusi 540x960 agar cepat di CPU.
    """
    if not HAS_MEDIAPIPE:
        return False

    cap = cv2.VideoCapture(bg_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    mask_w, mask_h = 540, 960
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(mask_mp4, fourcc, fps, (mask_w, mask_h), isColor=True)

    mp_selfie = mp.solutions.selfie_segmentation
    with mp_selfie.SelfieSegmentation(model_selection=1) as seg:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            small = cv2.resize(frame, (mask_w, mask_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            result = seg.process(rgb)
            mask = (result.segmentation_mask > 0.55).astype(np.uint8) * 255
            mask = cv2.GaussianBlur(mask, (7, 7), 0)
            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            writer.write(mask_bgr)

    cap.release()
    writer.release()
    return os.path.exists(mask_mp4) and os.path.getsize(mask_mp4) > 1000


def render_segment_hd(source_mp4, seg_start, seg_dur, segments, crop_w, width, height, ass_file, out_mp4, zoom_punch=False):
    x_expr, z_expr = build_dynamic_crop_and_zoom(segments, crop_w, width, zoom_punch=zoom_punch)

    vf_base = (
        f"crop={crop_w}:{height}:'{x_expr}':0,"
        f"scale=w='trunc(1080*({z_expr})/2)*2':h=-2:flags=lanczos:eval=frame,"
        f"crop=1080:1920:(iw-1080)*0.38:(ih-1920)*0.32,"
        f"setsar=1,"
        f"eq=contrast=1.12:saturation=0.92:brightness=-0.04,"
        f"vignette=angle=PI/4,"
        f"unsharp=5:5:0.75:3:3:0.35"
    )

    if ENABLE_TEXT_BEHIND_SUBJECT and HAS_MEDIAPIPE:
        bg_mp4 = out_mp4.replace(".mp4", "_bg.mp4")
        bg_txt_mp4 = out_mp4.replace(".mp4", "_bgtxt.mp4")
        mask_mp4 = out_mp4.replace(".mp4", "_mask.mp4")

        try:
            run_cmd([
                "ffmpeg", "-y",
                "-ss", f"{seg_start:.3f}",
                "-t", f"{seg_dur:.3f}",
                "-i", source_mp4,
                "-vf", vf_base,
                "-t", f"{seg_dur:.3f}",
                "-r", "30",
                "-video_track_timescale", "15360",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                bg_mp4
            ])

            run_cmd([
                "ffmpeg", "-y",
                "-i", bg_mp4,
                "-vf", f"ass={ass_file}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "copy",
                bg_txt_mp4
            ])

            print("   -> Memproses masker subjek untuk efek teks di belakang objek...")
            ok_mask = generate_person_mask_video(bg_mp4, mask_mp4)
            if ok_mask:
                fc = (
                    f"[2:v]scale=1080:1920,format=gray[m];"
                    f"[1:v][m]alphamerge[fg];"
                    f"[0:v][fg]overlay=0:0:shortest=1[outv]"
                )
                run_cmd([
                    "ffmpeg", "-y",
                    "-i", bg_txt_mp4,
                    "-i", bg_mp4,
                    "-i", mask_mp4,
                    "-filter_complex", fc,
                    "-map", "[outv]", "-map", "0:a?",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                    "-c:a", "copy",
                    out_mp4
                ])
                for tmp in (bg_mp4, bg_txt_mp4, mask_mp4):
                    if os.path.exists(tmp):
                        os.remove(tmp)
                return
            else:
                shutil.move(bg_txt_mp4, out_mp4)
                for tmp in (bg_mp4, mask_mp4):
                    if os.path.exists(tmp):
                        os.remove(tmp)
                return
        except Exception as e:
            print(f"   Peringatan segmentasi teks ({e}), beralih ke render teks biasa.")
            for tmp in (bg_mp4, bg_txt_mp4, mask_mp4):
                if os.path.exists(tmp):
                    os.remove(tmp)

    run_cmd([
        "ffmpeg", "-y",
        "-ss", f"{seg_start:.3f}",
        "-t", f"{seg_dur:.3f}",
        "-i", source_mp4,
        "-vf", f"{vf_base},ass={ass_file}",
        "-t", f"{seg_dur:.3f}",
        "-r", "30",
        "-video_track_timescale", "15360",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        out_mp4
    ])


def render_clips(clips, transcript_data):
    print("4. Merender klip 9:16 Full HD (kamera moody snap-zoom, teks bawah dagu red-glow, judul 14s, watermark & BGM)...")
    words = transcript_data.get("words", [])
    results_meta = []

    watermark_png = "work/watermark_satukutipan.png"
    create_watermark_png(watermark_png)

    for idx, clip in enumerate(clips, start=1):
        start_s = float(clip["start"])
        end_s = float(clip["end"])
        duration = end_s - start_s
        hl_words = clip.get("highlight_words", [])

        teaser_mp4 = f"work/teaser_{idx}.mp4"
        trans_mp4 = f"work/trans_{idx}.mp4"
        main_mp4 = f"work/main_{idx}.mp4"
        merged_mp4 = f"work/merged_{idx}.mp4"
        overlay_mp4 = f"work/overlay_{idx}.mp4"
        out_mp4 = f"output/klip_{idx}.mp4"

        ass_main = f"work/sub_main_{idx}.ass"
        ass_teaser = f"work/sub_teaser_{idx}.ass"
        banner_png = f"work/banner_{idx}.png"

        if SHOW_HOOK_BANNER:
            create_hook_banner_png(
                clip.get("hook_title", ""),
                clip.get("hook_badge", "Kritik Publik"),
                hl_words,
                banner_png
            )

        segs_main, crop_w, width, height = detect_speaker_segments("work/source.mp4", start_s, end_s)
        build_ass_subtitle(words, start_s, end_s, ass_main, highlight_words=hl_words)
        render_segment_hd(
            "work/source.mp4", start_s, duration,
            segs_main, crop_w, width, height, ass_main, main_mp4, zoom_punch=False
        )

        actual_dur = get_video_duration_sec(main_mp4) or duration
        teaser_win = resolve_teaser_window(clip, start_s, start_s + actual_dur, words)
        attached_teaser = False

        if teaser_win is not None:
            t_start, t_end = teaser_win
            t_dur = t_end - t_start
            if t_dur >= 2.2:
                try:
                    segs_t, crop_w_t, width_t, height_t = detect_speaker_segments("work/source.mp4", t_start, t_end)
                    build_ass_subtitle(words, t_start, t_end, ass_teaser, highlight_words=hl_words)
                    render_segment_hd(
                        "work/source.mp4", t_start, t_dur,
                        segs_t, crop_w_t, width_t, height_t, ass_teaser, teaser_mp4, zoom_punch=True
                    )

                    if ENABLE_TRANSITION:
                        build_transition_clip(clip.get("hook_badge", "Kritik Publik"), trans_mp4)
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
                            merged_mp4
                        ])
                        for tmp in (teaser_mp4, trans_mp4, main_mp4, concat_list):
                            if os.path.exists(tmp):
                                os.remove(tmp)
                        attached_teaser = True
                        print(f"Teaser ({t_dur:.1f}s) + Transisi Jeda digabungkan.")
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
                            merged_mp4
                        ])
                        for tmp in (teaser_mp4, trans_mp4, main_mp4):
                            if os.path.exists(tmp):
                                os.remove(tmp)
                        attached_teaser = True
                        print(f"Teaser ({t_dur:.1f}s) disambung mulus.")
                except Exception as e:
                    print(f"Peringatan transisi/teaser ({e}), memakai video utama HD.")

        if not attached_teaser:
            shutil.move(main_mp4, merged_mp4)

        apply_overlays(merged_mp4, banner_png if SHOW_HOOK_BANNER else None, watermark_png, overlay_mp4)
        if os.path.exists(merged_mp4):
            os.remove(merged_mp4)

        apply_backsound(overlay_mp4, out_mp4)
        if os.path.exists(overlay_mp4):
            os.remove(overlay_mp4)

        print(f"Selesai merender Full HD + BGM Ambient: {out_mp4}")

        clip["file"] = out_mp4
        results_meta.append(clip)

    with open("output/hasil_kurasi.json", "w", encoding="utf-8") as f:
        json.dump(results_meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    download_video()
    transcript = transcribe_audio()
    clips = curate_viral_clips(transcript)
    render_clips(clips, transcript)
