# remote_tts_plugin.py
import requests
import io
import wave
import numpy as np
from livekit.agents import tts  # Correct import path
from livekit import rtc

class RemoteParlerTTS(tts.TTS):
    def __init__(self, endpoint="http://5.37.225.75:41190/generate_tts", sample_rate=22050):
        super().__init__(streaming_supported=True)
        self.endpoint = endpoint
        self.sample_rate = sample_rate

    def stream(self, text: str) -> tts.SynthesisStream:
        payload = {
            "prompt": text,
            "description": "A clear voice with natural intonation."
        }
        response = requests.post(self.endpoint, json=payload, stream=True, timeout=10)
        if response.status_code != 200:
            raise Exception(f"TTS server error: {response.text}")

        synthesis_stream = tts.SynthesisStream(sample_rate=self.sample_rate, channels=1)
        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                break
            wav_io = io.BytesIO(chunk)
            with wave.open(wav_io, "rb") as wav_file:
                audio_data = wav_file.readframes(wav_file.getnframes())
                synthesis_stream.push_frame(rtc.AudioFrame(
                    data=audio_data,
                    sample_rate=self.sample_rate,
                    num_channels=1,
                    samples_per_channel=len(np.frombuffer(audio_data, dtype=np.int16))
                ))
        return synthesis_stream

    async def synthesize(self, text: str) -> tts.SynthesizedAudio:
        synthesis_stream = self.stream(text)
        audio_data = bytearray()
        for frame in synthesis_stream:
            audio_data.extend(frame.data)
        return tts.SynthesizedAudio(
            text=text,
            data=bytes(audio_data),
            sample_rate=self.sample_rate
        )
