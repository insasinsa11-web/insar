"""Превращает обычную речь в шёпот: заменяет звук связок шумом и подгоняет тембр под образец шёпота."""
import numpy as np

N = 1024       # окно ~43 мс при 24 кГц
LIFTER = 60    # 2,5 мс: выше начинается тон голоса


def voiced_share(x, sr):
    """Доля речи, где звучат связки: у шёпота около 0, у обычного голоса больше 0,7."""
    import librosa
    y = librosa.resample(np.asarray(x, dtype=np.float32), orig_sr=sr, target_sr=16000)
    _, voiced, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000)
    rms = librosa.feature.rms(y=y)[0]
    n = min(len(rms), len(voiced))
    active = rms[:n] > rms.max() * 0.08
    return (voiced[:n] & active).sum() / max(1, active.sum())


def _envelope_db(x):
    """Огибающая спектра без гармоник голоса (кепстральное сглаживание), дБ."""
    import librosa
    log = np.log(np.abs(librosa.stft(x, n_fft=N, hop_length=N // 4)) + 1e-7)
    cep = np.fft.irfft(log, axis=0)
    cep[LIFTER:-LIFTER] = 0
    return np.fft.rfft(cep, axis=0).real * 8.686


def _mean(env):
    level = env.max(0)
    return env[:, level > level.max() - 25].mean(1)


def whisperize(x, sr, ref, gain_db=-5.0):
    """x: речь, ref: настоящий шёпот того же человека (та же частота). Громкость: gain_db к исходной."""
    import librosa
    env = _envelope_db(x)
    diff = _mean(_envelope_db(ref)) - _mean(env)
    diff = np.clip(diff - diff.mean(), -15, 15)[:, None]
    noise = librosa.stft(np.random.default_rng(0).standard_normal(len(x)).astype(np.float32), n_fft=N, hop_length=N // 4)
    y = librosa.istft(noise * 10 ** ((env + diff) / 20), hop_length=N // 4, length=len(x))
    y *= np.sqrt((x ** 2).mean() / ((y ** 2).mean() + 1e-12)) * 10 ** (gain_db / 20)
    return (y * min(1.0, 0.9 / (np.abs(y).max() + 1e-9))).astype(np.float32)
