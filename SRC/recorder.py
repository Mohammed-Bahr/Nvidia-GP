"""
Microphone recorder. start() / stop() are called from the hotkey thread.

The InputStream is opened ONCE and kept running; the callback only buffers
frames while a recording is active. Re-opening the stream on every keypress
costs 50-200ms of PortAudio setup, which clips the first syllable of fast
speech -- with a persistent stream, capture starts on the exact frame the
key goes down. Audio is buffered in memory as float32 mono at
config.SAMPLE_RATE, exactly what whisper.transcribe() expects.
"""
import threading  # a lock protects shared state between two threads (hotkey + audio callback)

import numpy as np  # array library -- Whisper wants one flat float32 numpy array
import sounddevice as sd  # Python bindings for PortAudio: opens/reads the microphone

import config


class Recorder:
    def __init__(self, samplerate=config.SAMPLE_RATE, channels=config.CHANNELS):
        self.samplerate = samplerate  # 16000 Hz (Whisper's native rate)
        self.channels = channels      # 1 = mono
        self._frames = []             # list of small numpy chunks captured while recording
        self._lock = threading.Lock() # guards _frames/_recording: callback thread vs hotkey thread
        self._recording = False       # flag the audio callback checks each frame
        self._stream = None           # the persistent PortAudio stream object
        self._open_stream()           # open mic NOW, at app startup

    def _open_stream(self):
        """Open the microphone once and start it running forever."""
        try:
            self._stream = sd.InputStream(
                samplerate=self.samplerate,   # record at 16 kHz...
                channels=self.channels,       # ...mono...
                dtype="float32",              # ...float32 samples (Whisper's format)
                callback=self._callback,      # PortAudio calls this ~every 10-30ms with fresh audio
            )
            self._stream.start()              # begin pulling audio from the driver
        except Exception as e:
            # No mic / no portaudio? Don't crash the whole app -- just report.
            print(f"[recorder] failed to open microphone: {e}")
            self._stream = None

    def _callback(self, indata, frames, time_info, status):
        """Runs on PortAudio's private thread with each new chunk of audio.

        indata is shape (frames, channels) -- e.g. (480, 1) for ~30ms of mono.
        """
        if status:
            print(f"[recorder] status: {status}")  # overflow etc. -- informational only
        with self._lock:                          # don't touch shared state without the lock
            if self._recording:                   # buffer ONLY while a session is live
                self._frames.append(indata.copy())  # copy! PortAudio reuses this buffer next frame

    def start(self):
        """Begin buffering (hotkey went down). Cheap: no device I/O at all."""
        with self._lock:
            if self._recording:
                return                            # already recording -- ignore duplicate press
            self._frames = []                     # discard any stale frames
            self._recording = True                # callback starts appending from now on

    def stop(self) -> np.ndarray:
        """Stop buffering (hotkey went up); return all audio as ONE flat array."""
        with self._lock:
            was_recording = self._recording       # remember state before clearing it
            self._recording = False               # callback stops appending immediately
            if not was_recording or not self._frames:
                self._frames = []
                return np.zeros((0,), dtype=np.float32)  # empty recording -> empty array
            # Join N chunks of shape (n_i, 1) into (total, 1), then flatten to
            # a 1-D array of raw samples -- exactly what Whisper expects.
            audio = np.concatenate(self._frames, axis=0).flatten().astype(np.float32)
            self._frames = []                     # free memory for the next clip
            return audio

    def close(self):
        """Shut down at exit."""
        with self._lock:
            self._recording = False               # stop the callback from buffering
        if self._stream is not None:
            self._stream.stop()                   # release the microphone hardware
            self._stream.close()
            self._stream = None
