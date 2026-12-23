#!/usr/bin/env python3
"""Озвучка текста клонированным голосом (Qwen3-TTS Base, Apache-2.0), на CPU или GPU.

Регистрация голоса:  speak.py --ref запись.m4a --enroll
Озвучка:             speak.py --text "Привет!" -o out.wav
                     speak.py --file script.txt -o out.wav

Манеры: на каждую нужен свой образец (--enroll --style whisper|emotion|normal).
В тексте: «[шёпот] Тихо... [эмоция] Смотрите! [обычный] По порядку.» Пометка действует до следующей.
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VOICE_ROOT", Path.home() / ".ozvuchka"))
MODELS = ROOT / "models"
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
    (out / "ref.json").write_text(json.dumps({"text": text}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Расшифровка образца (проверьте, она влияет на качество):", text)


STYLES = {"обычный": "normal", "эмоция": "emotion", "шёпот": "whisper", "шепот": "whisper"}
TAG = re.compile(r"\[(" + "|".join(STYLES) + r")\]", re.I)


def styled(text):
    """Режет текст по пометкам манеры: [(манера, текст), ...]."""
    parts = TAG.split(text)
    pairs = [("normal", parts[0])] + [(STYLES[t.lower()], x) for t, x in zip(parts[1::2], parts[2::2])]
    return [(s, c) for s, x in pairs for c in chunks(x)]


def max_seconds(text):
    """Дольше этого фраза звучать не может: значит, модель не остановилась вовремя."""
    return len(text) / 6 + 4


def style_dir(voice, style):
    return voice if style == "normal" else voice / style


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
    for stream in (sys.stdout, sys.stderr):  # консоль Windows не всегда в UTF-8
        stream.reconfigure(encoding="utf-8", errors="replace")
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--ref"); a.add_argument("--ref-text"); a.add_argument("--enroll", action="store_true")
    a.add_argument("--ref-lang", default="ru", help="язык образца: ru, en, …")
    a.add_argument("--start", type=float, default=0); a.add_argument("--seconds", type=float, default=15)
    a.add_argument("--voice", type=Path, default=MINE)
    a.add_argument("--style", default="normal", choices=sorted(set(STYLES.values())))
    a.add_argument("--text"); a.add_argument("--file"); a.add_argument("-o", "--out", default="out.wav")
    a.add_argument("--language", default="Russian"); a.add_argument("--model", default="1.7b", choices=["1.7b", "0.6b"])
    a = a.parse_args()
    if a.enroll:
        if not a.ref:
            sys.exit("Нужен --ref с записью голоса")
        enroll(a.ref, a.ref_text, style_dir(a.voice, a.style), a.start, a.seconds, a.ref_lang)
    text = Path(a.file).read_text(encoding="utf-8-sig") if a.file else a.text
    if not text:
        return
    script = styled(text)
    for st in {s for s, _ in script}:
        if not (style_dir(a.voice, st) / "ref.wav").exists():
            sys.exit(f"Нет образца для манеры {st}: speak.py --ref запись --enroll --style {st}")

    import numpy as np, soundfile as sf, torch
    from qwen_tts import Qwen3TTSModel
    from whisperize import voiced_share, whisperize
    gpu = torch.cuda.is_available()
    t = time.time()
    model = Qwen3TTSModel.from_pretrained(str(MODELS / f"qwen3-tts-{a.model}"), device_map="cuda:0" if gpu else "cpu",
                                          dtype=torch.bfloat16 if gpu else torch.float32)
    prompts = {}
    for st in {s for s, _ in script}:
        d = style_dir(a.voice, st)
        prompts[st] = model.create_voice_clone_prompt(ref_audio=str(d / "ref.wav"),
                                                      ref_text=json.loads((d / "ref.json").read_text(encoding="utf-8"))["text"])
    print(f"модель загружена за {time.time() - t:.0f} с", flush=True)
    t, sr, best, left = time.time(), 24000, {}, sorted(range(len(script)), key=lambda k: script[k][0] == "whisper")
    size = 4 if gpu else 2  # больше не помещается в память обычного компьютера
    for attempt in range(2):  # читаем пачками; сорвавшийся шёпот перечитываем
        retry = []
        groups = [[k for k in left if (script[k][0] == "whisper") == w] for w in (False, True)]
        for ids in [g[i:i + size] for g in groups for i in range(0, len(g), size)]:
            # шёпот устойчивее при меньшей случайности
            calm = {"temperature": 0.5, "subtalker_temperature": 0.5} if script[ids[0]][0] == "whisper" else {}
            wavs, sr = model.generate_voice_clone(
                text=[script[k][1] for k in ids], language=[a.language] * len(ids),
                voice_clone_prompt=[prompts[script[k][0]][0] for k in ids],
                max_new_tokens=int(12.5 * max(max_seconds(script[k][1]) for k in ids)) + 5, **calm)  # 12,5 токена в секунду
            for k, wav in zip(ids, wavs):
                share = voiced_share(wav, sr) if script[k][0] == "whisper" else 0.0
                if len(wav) / sr >= max_seconds(script[k][1]):
                    share += 1
                if k not in best or share < best[k][0]:
                    best[k] = (share, wav)
                if best[k][0] >= 0.25:
                    retry.append(k)
            print(f"проход {attempt + 1}: готово {len(best)} из {len(script)}, перечитать {len(retry)}", flush=True)
        left = retry
        if not left:
            break
    for k in left:
        if best[k][0] >= 1 or script[k][0] != "whisper":
            print("ВНИМАНИЕ, фраза прочитана с лишним звуком, проверьте на слух:", script[k][1])
            continue
        import librosa
        print("шёпот сорвался на голос, исправляю обработкой:", script[k][1])
        ref, _ = librosa.load(str(style_dir(a.voice, "whisper") / "ref.wav"), sr=sr)
        best[k] = (0.0, whisperize(best[k][1], sr, ref))
    parts = []
    for k in range(len(script)):
        parts += [best[k][1], np.zeros(int(sr * 0.25), dtype=np.float32)]
    audio = np.concatenate(parts[:-1])
    sf.write(a.out, audio, sr)
    print(f"{a.out}: {len(audio) / sr:.1f} с звука за {time.time() - t:.0f} с")


if __name__ == "__main__":
    main()
