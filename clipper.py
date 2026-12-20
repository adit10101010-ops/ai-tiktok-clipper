import os
import glob
import json
import shutil
import subprocess
import requests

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
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=s=x:p=0",
            path
        ], text=True).strip()
        w, h = out.split("x")
        return int(w), int(h)
    except Exception:
        return 0, 0


def cleanup_source_temp():
    for f in glob.glob("work/source.mp4*"):
        try:
            os.remove(f)
        except OSError:
            pass


def download_via_cobalt(url, out_path):
    """Jalur cadangan menggunakan Cobalt API publik jika yt-dlp terkena 429/403."""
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
    print("1. Mengunduh video sumber kualitas tinggi (16:9 landscape)...")
    if "drive.google.com" in VIDEO_URL:
        run_cmd(["gdown", "--fuzzy", VIDEO_URL, "-O", "work/source.mp4"])
    else:
        clean_url = VIDEO_URL.split("?si=")[0].split("&si=")[0]
        fmt = (
            "bestvideo[height<=1080]+bestaudio/"
            "bestvideo[height<=1440]+bestaudio/"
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
                "-S", "res:1080,vbr,abr",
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
                    f"Semua jalur unduhan YouTube (yt-dlp & Cobalt) gagal. Detail: {last_err}"
                )

    w, h = get_video_resolution("work/source.mp4")
    print(f"Resolusi final video sumber: {w}x{h}")

    run_cmd([
        "ffmpeg", "-y", "-i", "work/source.mp4",
        "-vn", "-ar", "16000", "-ac", "1", "-b:a", "32k",
        "work/audio.mp3"
    ])


def transcribe_audio():
    print("2. Membuat transkrip dengan Groq Whisper...")
    with open("work/audio.mp3", "rb") as f:
        res = requests.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            files={"file": ("audio.mp3", f, "audio/mpeg")},
            data={
                "model": "whisper-large-v3",
                "language": "id",
                "response_format": "verbose_json",
                "timestamp_granularities[]": ["segment"]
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


def curate_key_clips(transcript_data):
    print(f"3. Memilih {NUM_CLIPS} potongan paling penting / poin utama (target {CLIP_DURATION}) dengan Gemini AI...")
    segments = transcript_data.get("segments", [])
    compact_transcript = "\n".join(
        [f"[{s['start']:.1f}s - {s['end']:.1f}s] {s['text'].strip()}" for s in segments]
    )

    prompt = f"""
Kamu adalah editor & kurator konten video cerdas Indonesia.
Analisis transkrip video berikut dan pilih {NUM_CLIPS} potongan yang paling bagus, penting, berisi poin utama/daging, fakta menarik, atau argumen paling kuat.

Aturan ketat:
1. Durasi tiap klip berada di kisaran {CLIP_DURATION}, dimulai tepat pada awal kalimat/pembahasan yang jelas dan berakhir tuntas di akhir poin/argumen (jangan memotong di tengah kalimat).
2. Prioritaskan bagian yang benar-benar berisi inti pembahasan, insight penting, kritik tajam, atau data/fakta menarik—hindari basa-basi pembuka atau iklan.
3. 'title': judul singkat & jelas yang menggambarkan inti poin dalam klip (5 sampai 9 kata).
4. 'key_point': 1 kalimat inti/kesimpulan utama dari potongan tersebut.
5. 'caption': ringkasan padat gaya editorial (1 sampai 2 kalimat tegas, tanpa pertanyaan pancingan), diakhiri 4 sampai 5 hashtag relevan termasuk #satukutipan.

Keluarkan HANYA JSON valid dengan struktur:
{{
  "clips": [
    {{
      "start": 120.5,
      "end": 205.0,
      "title": "Akar masalah lemahnya pengawasan kebijakan publik",
      "key_point": "Aturan yang baik tidak akan berdampak jika penegakannya di lapangan tidak konsisten.",
      "caption": "Banyak kebijakan terdengar ideal di atas kertas, namun sering kehilangan dampak di lapangan karena lemahnya pengawasan dan konsistensi eksekusi. #satukutipan #podcastindonesia #politik #isuterkini #kebijakanpublik",
      "reason": "Alasan singkat kenapa segmen ini penting dan layak dipotong"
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
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4}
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


def cut_landscape_clips(clips):
    print("4. Memotong klip bersih format 16:9 landscape (1920x1080)...")
    results_meta = []

    for idx, clip in enumerate(clips, start=1):
        start_s = max(0.0, float(clip["start"]))
        end_s = float(clip["end"])
        duration = max(1.0, end_s - start_s)
        out_mp4 = f"output/klip_{idx}_16x9.mp4"

        # Memastikan output selalu 16:9 (1920x1080) tanpa distorsi & tanpa teks/overlay apa pun
        vf_landscape = (
            "scale=1920:1080:force_original_aspect_ratio=decrease,"
            "pad=1920:1080:(ow-iw)/2:(oh-ih)/2:black,"
            "setsar=1"
        )

        run_cmd([
            "ffmpeg", "-y",
            "-ss", f"{start_s:.3f}",
            "-t", f"{duration:.3f}",
            "-i", "work/source.mp4",
            "-vf", vf_landscape,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-movflags", "+faststart",
            out_mp4
        ])

        print(f"Selesai memotong: {out_mp4} ({duration:.1f}s) - {clip.get('title', '')}")
        clip["file"] = out_mp4
        clip["duration_sec"] = round(duration, 1)
        results_meta.append(clip)

    with open("output/hasil_kurasi.json", "w", encoding="utf-8") as f:
        json.dump(results_meta, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    download_video()
    transcript = transcribe_audio()
    clips = curate_key_clips(transcript)
    cut_landscape_clips(clips)
