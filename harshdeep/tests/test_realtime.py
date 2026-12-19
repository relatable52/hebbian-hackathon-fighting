import tempfile
import unittest
import wave
from pathlib import Path

from acoustic_robotics.contracts import Phase
from acoustic_robotics.realtime import TimedReplayAudio


class TimedReplayTests(unittest.TestCase):
    def test_preserves_pcm_partial_window_and_original_time(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'input.wav'
            pcm = b'\x01\x11' * 4100
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((1, 2, 8000, 0, 'NONE', 'not compressed'))
                wav.writeframes(pcm)
            now = [1_000_000_000]
            def sleep(seconds):
                now[0] += round(seconds * 1e9)
            with TimedReplayAudio(path, window_s=.25, clock_ns=lambda: now[0], sleep=sleep) as source:
                windows = list(source.windows())
                self.assertEqual(b''.join(x.pcm16 for x in windows), pcm)
                self.assertEqual([len(c.pcm16)//2 for c in windows], [2000, 2000, 100])
                self.assertEqual(now[0], 1_512_500_000)
                self.assertTrue(source.eof)
                self.assertEqual(windows[0].end_monotonic_ns, windows[1].start_monotonic_ns)
                self.assertAlmostEqual(source.media_time_s, .5125)
                with self.assertRaises(RuntimeError):
                    source.capture(Phase.LISTEN)

    def test_rejects_stereo(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'stereo.wav'
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((2, 2, 8000, 0, 'NONE', 'not compressed'))
                wav.writeframes(b'\x00' * 16)
            with self.assertRaises(ValueError):
                TimedReplayAudio(path)
