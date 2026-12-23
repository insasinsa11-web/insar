# Озвучка собственным голосом

```bash
voice/setup.sh                                   # установка (--studio: ещё и VoiceStudio)
PY=/home/user/voice/.venv/bin/python
$PY voice/speak.py --enroll --ref запись.m4a     # один раз: зарегистрировать голос
$PY voice/speak.py --file script.txt -o out.wav  # озвучить
```

Берутся первые 15 секунд записи; другой отрезок задают `--start` и `--seconds`.
Расшифровка делается автоматически, точный текст можно передать через `--ref-text`.

Папка `voice/my_voice/` с образцом голоса исключена из git.

## Лицензии

| Компонент | Лицензия | Коммерческое использование |
|---|---|---|
| Qwen3-TTS 1.7B Base (используется здесь) | Apache-2.0 | да |
| VoiceStudio, приложение | AGPL-3.0 | да, на условиях AGPL |
| OmniVoice, модель VoiceStudio по умолчанию | CC-BY-NC | **нет** |
