#!/usr/bin/env python3
"""Озвучка текста клонированным голосом (Qwen3-TTS Base, Apache-2.0), на CPU или GPU.

Регистрация голоса:  speak.py --ref запись.m4a --enroll
Озвучка:             speak.py --text "Привет!" -o out.wav
                     speak.py --file script.txt -o out.wav
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("VOICE_MODELS", "/home/user/voice/models"))
MINE = HERE / "my_voice"


# Паузы длиннее 0,45 с сокращаются (модель копирует ритм образца), громкость выравнивается.
CLEAN = ("silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.1:"
         "stop_periods=-1:stop_duration=0.45:stop_threshold=-42dB,loudnorm=I=-20:TP=-2")


def enroll(src, text, out, start, seconds, lang):
    """Готовит образец: моно 24 кГц, вырезка, чистка пауз, плюс точная расшифровка."""
    out.mkdir(parents=True, exist_ok=True)
    wav = out / "ref.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", str(src),
                    "-vn", "-af", CLEAN, "-ac", "1", "-ar", "24000", str(wav)], check=True)
    if not text:
        from faster_whisper import WhisperModel
        segs, _ = WhisperModel(str(MODELS / "whisper-small"), compute_type="int8").transcribe(str(wav), language=lang)
        text = " ".join(s.text.strip() for s in segs)
    (out / "ref.json").write_text(json.dumps({"text": text}, ensure_ascii=False, indent=1))
    print("Расшифровка образца (проверьте, она влияет на качество):", text)


def chunks(text, limit=280):
    """Делит по предложениям: длинные куски модель читает хуже."""
    for para in filter(None, (p.strip() for p in text.split("\n"))):
        buf = ""
        for s in re.split(r"(?<=[.!?…])\s+", para):
            if buf and len(buf) + len(s) > limit:
                yield buf
                buf = s
            else:
                buf = f"{buf} {s}".strip()
        if buf:
            yield buf


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--ref"); a.add_argument("--ref-text"); a.add_argument("--enroll", action="store_true")
    a.add_argument("--ref-lang", default="ru", help="язык образца: ru, en, …")
    a.add_argument("--start", type=float, default=0); a.add_argument("--seconds", type=float, default=15)
    a.add_argument("--voice", type=Path, default=MINE)
    a.add_argument("--text"); a.add_argument("--file"); a.add_argument("-o", "--out", default="out.wav")
    a.add_argument("--language", default="Russian"); a.add_argument("--model", default="1.7b", choices=["1.7b", "0.6b"])
    a = a.parse_args()
    if a.enroll:
        if not a.ref:
            sys.exit("Нужен --ref с записью голоса")
        enroll(a.ref, a.ref_text, a.voice, a.start, a.seconds, a.ref_lang)
    text = Path(a.file).read_text() if a.file else a.text
    if not text:
        return
    if not (a.voice / "ref.wav").exists():
        sys.exit("Голос не зарегистрирован: сначала speak.py --ref запись --enroll")

    import numpy as np, soundfile as sf, torch
    from qwen_tts import Qwen3TTSModel
    gpu = torch.cuda.is_available()
    t = time.time()
    model = Qwen3TTSModel.from_pretrained(str(MODELS / f"qwen3-tts-{a.model}"), device_map="cuda:0" if gpu else "cpu",
                                          dtype=torch.bfloat16 if gpu else torch.float32)
    prompt = model.create_voice_clone_prompt(ref_audio=str(a.voice / "ref.wav"),
                                             ref_text=json.loads((a.voice / "ref.json").read_text())["text"])
    print(f"модель загружена за {time.time() - t:.0f} с", flush=True)
    t, parts, sr = time.time(), [], 24000
    for c in chunks(text):
        wavs, sr = model.generate_voice_clone(text=c, language=a.language, voice_clone_prompt=prompt)
        parts += [wavs[0], np.zeros(int(sr * 0.25), dtype=np.float32)]
    audio = np.concatenate(parts[:-1])
    sf.write(a.out, audio, sr)
    print(f"{a.out}: {len(audio) / sr:.1f} с звука за {time.time() - t:.0f} с")


if __name__ == "__main__":
    main()
