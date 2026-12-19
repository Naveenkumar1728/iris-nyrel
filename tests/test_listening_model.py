"""The listening loop end to end on REAL audio models: Silero VAD and whisper.cpp (model tier).

Synthetic speech, not his: her own voice (Kokoro) renders two sentences with a pause between and
silence around them, at the capture format (48 kHz, stereo). The real VAD, decimator and hearing
run inside `ListeningLoop`; only the worker and playback are stand-ins (no LLM). What must come
out: one turn per sentence, carrying the words the engine heard and nothing else.

Model tier: it loads Kokoro, Silero and whisper.cpp. Slow.
"""

import numpy as np
import pytest

from nyrel import config

pytestmark = pytest.mark.model

SENTENCES = ("The hot coffee is finally ready on the counter.",
             "Morning traffic was absolutely brutal on the highway today.")


@pytest.fixture(scope="module")
def speech():
    from scipy.signal import resample_poly

    from nyrel.voice.kokoro import KokoroVoice

    voice = KokoroVoice()
    pieces = []
    for sentence in SENTENCES:
        pieces.append(np.zeros(int(1.0 * config.VOICE_SAMPLE_RATE), np.float32))
        pieces.append(voice.render(sentence, dominance=0.0).astype(np.float32))
        pieces.append(np.zeros(int(2.0 * config.VOICE_SAMPLE_RATE), np.float32))   # longer than the end pause
    mono = resample_poly(np.concatenate(pieces), 2, 1).astype(np.float32)      # 24 kHz -> 48 kHz
    return np.stack([mono, mono], axis=1)


def test_two_spoken_sentences_become_two_turns_of_the_words_heard(speech):
    from test_listening import FakePlayback, FakeVoice, FakeWorker

    from app.listen import ListeningLoop
    from nyrel.stt.hearing import Hearing
    from nyrel.stt.vad import Decimator, SileroVAD
    from nyrel.stt.whispercpp import WhisperCppTranscriber

    worker = FakeWorker()
    loop = ListeningLoop(worker, Hearing(WhisperCppTranscriber()), SileroVAD(), Decimator(), FakeVoice(),
                         FakePlayback(), headphones=True)
    block = int(0.080 * 48000)
    for k in range(0, len(speech), block):
        loop.feed(speech[k:k + block])
        loop.poll()
        if worker.futures and not worker.futures[-1].done():
            worker.futures[-1].set_exception(RuntimeError("no LLM in this test"))
    for _ in range(5):
        loop.poll()
    heard = [t[0] for t in worker.turns]
    assert len(heard) == 2, heard
    for said, sentence in zip(heard, SENTENCES):
        target = set(sentence.lower().strip(".").split())
        words = set(said.lower().replace(".", "").replace(",", "").split())
        assert len(target & words) >= 0.7 * len(target), (said, sentence)
    assert all(loudness > 0.0 for _, loudness in worker.turns)
