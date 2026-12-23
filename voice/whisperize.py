"""Превращает обычную речь в шёпот: убирает тон связок (WORLD) и подгоняет тембр под образец шёпота."""
import numpy as np
import pyworld as pw


def voiced_share(x, sr):
    """Доля речи, где звучат связки: у шёпота около 0, у обычного голоса больше 0,7."""
    import librosa
    y = librosa.resample(np.asarray(x, dtype=np.float32), orig_sr=sr, target_sr=16000)
    _, voiced, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000)
    rms = librosa.feature.rms(y=y)[0]
    n = min(len(rms), len(voiced))
    active = rms[:n] > rms.max() * 0.08
    return (voiced[:n] & active).sum() / max(1, active.sum())


def _envelope(x, sr):
    x = x.astype(np.float64)
    f0, t = pw.harvest(x, sr)
    return f0, t, pw.cheaptrick(x, f0, t, sr)


def _mean_db(sp):
    e = sp.sum(1)
    return 10 * np.log10(sp[e > e.max() * 0.01].mean(0) + 1e-12)


def whisperize(x, sr, ref, gain_db=-5.0):
    """x: речь, ref: настоящий шёпот того же человека (та же частота). Громкость: gain_db к исходной."""
    f0, t, sp = _envelope(x, sr)
    diff = _mean_db(_envelope(ref, sr)[2]) - _mean_db(sp)
    k = max(3, int(300 / (sr / 2) * len(diff))) | 1            # сглаживание ~300 Гц
    diff = np.convolve(np.pad(diff, k // 2, mode="edge"), np.ones(k) / k, "valid")
    diff = np.clip(diff - diff.mean(), -15, 15)
    y = pw.synthesize(np.zeros_like(f0), sp * 10 ** (diff / 10), np.ones_like(sp), sr)[:len(x)]
    y *= np.sqrt((x ** 2).mean() / ((y ** 2).mean() + 1e-12)) * 10 ** (gain_db / 20)
    return (y * min(1.0, 0.9 / (np.abs(y).max() + 1e-9))).astype(np.float32)
