"""Offline Mandarin prompts for the local intervention countdown on Windows."""

from __future__ import annotations

from array import array
import base64
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock
import wave
import winsound


_CUE_FILES = {3: "3.wav", 2: "2.wav", 1: "1.wav", "ready": "ready.wav"}
_SYNTHESIZE = """
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$clips = [ordered]@{
    '3.wav' = '三'
    '2.wav' = '二'
    '1.wav' = '一'
    'ready.wav' = '开始人工接管'
}
$voice = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $mandarin = $voice.GetInstalledVoices() |
        Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq 'zh-CN' } |
        Select-Object -First 1
    if (-not $mandarin) { throw 'Mandarin speech is unavailable.' }
    $voice.SelectVoice($mandarin.VoiceInfo.Name)
    $voice.Rate = 2
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
        16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono
    )
    foreach ($clip in $clips.GetEnumerator()) {
        $voice.SetOutputToWaveFile((Join-Path $env:PI05_COUNTDOWN_WAV_DIR $clip.Key), $format)
        $voice.Speak($clip.Value)
        $voice.SetOutputToNull()
    }
} finally {
    $voice.Dispose()
}
"""


def _bake(directory):
    command = base64.b64encode(_SYNTHESIZE.encode("utf-16-le")).decode("ascii")
    environment = {
        **os.environ,
        "PI05_COUNTDOWN_WAV_DIR": str(directory),
    }
    try:
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", command],
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=20,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError("Could not prepare the offline Mandarin countdown voice.") from error

    return {
        cue: _prepare_clip(directory / filename, maximum_s=2.5 if cue == "ready" else 1.0)
        for cue, filename in _CUE_FILES.items()
    }


def _prepare_clip(path, maximum_s):
    with wave.open(str(path), "rb") as clip:
        rate = clip.getframerate()
        if (clip.getnchannels(), clip.getsampwidth(), rate, clip.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError(f"Unexpected PCM format for countdown cue {path.name}.")
        samples = array("h", clip.readframes(clip.getnframes()))

    # The voice adds more than half a second of trailing silence. Keep short
    # margins around the utterance so a later digit never interrupts speech.
    silence_threshold = 96
    first = next((i for i, sample in enumerate(samples) if abs(sample) > silence_threshold), None)
    if first is None:
        raise ValueError(f"Silent countdown cue {path.name}.")
    trailing = next(i for i, sample in enumerate(reversed(samples)) if abs(sample) > silence_threshold)
    samples = samples[max(0, first - rate // 25):len(samples) - trailing + (rate * 2 // 25)]
    duration = len(samples) / rate
    if not 0 < duration < maximum_s:
        raise ValueError(f"Unexpected duration for countdown cue {path.name}.")

    gain = 16000 / max(abs(sample) for sample in samples)
    normalized = array("h", (round(sample * gain) for sample in samples))
    with wave.open(str(path), "wb") as clip:
        clip.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        clip.writeframes(normalized.tobytes())
    return duration


class CountdownVoice:
    """Pre-render short cues before the control loop and play them asynchronously."""

    def __init__(self):
        self._lock = Lock()
        self._temporary = None
        self._durations = {}
        self._playing = False

    @property
    def durations_s(self) -> dict[int | str, float]:
        with self._lock:
            return dict(self._durations)

    def __enter__(self):
        with self._lock:
            if self._temporary is not None:
                raise RuntimeError("The countdown voice is already prepared.")
            temporary = TemporaryDirectory(prefix="pi05-countdown-voice-")
            try:
                self._durations = _bake(Path(temporary.name))
            except BaseException:
                temporary.cleanup()
                raise
            self._temporary = temporary
        return self

    def speak(self, cue: int | str) -> None:
        """Play a numbered cue or the 'ready' announcement."""
        if type(cue) not in (int, str) or cue not in _CUE_FILES:
            raise ValueError(f"Unknown countdown cue {cue!r}.")
        with self._lock:
            if self._temporary is None:
                raise RuntimeError("Prepare the countdown voice before playback.")
            clip = Path(self._temporary.name) / _CUE_FILES[cue]
            winsound.PlaySound(str(clip), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
            self._playing = True

    def _cancel_playback(self):
        if self._playing:
            winsound.PlaySound(None, 0)
            self._playing = False

    def cancel(self) -> None:
        """Stop the current cue immediately. Harmless when idle."""
        with self._lock:
            self._cancel_playback()

    def __exit__(self, exception_type, exception, traceback):
        with self._lock:
            if self._temporary is not None:
                try:
                    self._cancel_playback()
                finally:
                    self._temporary.cleanup()
                    self._temporary = None
                    self._durations = {}
