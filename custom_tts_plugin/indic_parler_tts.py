import asyncio
import aiohttp
import numpy as np
from livekit import agents, rtc
from livekit.agents.tts import TTS, SynthesizedAudio, TTSSegment

class IndicParlerTTS(TTS):
    def __init__(self, api_url="http://5.37.225.75:41190/tts", sample_rate=22050, channels=1):
        """
        Initialize the Indic Parler TTS plugin.
        :param api_url: URL of your Unigon API endpoint.
        :param sample_rate: Audio sample rate (match your model's output).
        :param channels: Number of audio channels (usually 1 for mono).
        """
        super().__init__(streaming_supported=True)
        self.api_url = api_url
        self.sample_rate = sample_rate
        self.channels = channels

    async def synthesize(self, text: str) -> SynthesizedAudio:
        """
        Non-streaming synthesis (optional but included for completeness).
        """
        async with aiohttp.ClientSession() as session:
            async with session.post(self.api_url, json={"text": text}) as resp:
                if resp.status != 200:
                    raise Exception(f"API error: {resp.status}")
                audio_data = await resp.read()
                audio_array = np.frombuffer(audio_data, dtype=np.float32)  # Adjust dtype if needed
                frame = rtc.AudioFrame(
                    data=audio_array.tobytes(),
                    sample_rate=self.sample_rate,
                    num_channels=self.channels,
                    samples_per_channel=len(audio_array) // self.channels
                )
                return SynthesizedAudio(frame=frame, text=text)

    def stream(self) -> "IndicParlerTTSStream":
        """
        Create a streaming TTS instance.
        """
        return IndicParlerTTSStream(self)

class IndicParlerTTSStream:
    def __init__(self, tts: IndicParlerTTS):
        self.tts = tts
        self.queue = asyncio.Queue()
        self._task = None
        self._running = True

    def push_text(self, text: str):
        """
        Push text to the stream for processing.
        """
        self.queue.put_nowait(text)

    def flush(self):
        """
        Mark the end of a segment (optional for your use case).
        """
        self.queue.put_nowait(None)  # Use None as a flush signal

    def end_input(self):
        """
        Signal that no more input will be provided.
        """
        self._running = False
        self.queue.put_nowait(None)

    async def __aiter__(self):
        """
        Async iterator to yield audio frames.
        """
        self._task = asyncio.create_task(self._process_stream())
        while self._running or not self.queue.empty():
            audio = await self.queue.get()
            if audio is not None:
                yield audio
        if self._task:
            await self._task

    async def _process_stream(self):
        """
        Process text from the queue and fetch audio from the Unigon API.
        """
        async with aiohttp.ClientSession() as session:
            while self._running or not self.queue.empty():
                text = await self.queue.get()
                if text is None:  # Flush signal
                    continue
                async with session.post(self.tts.api_url, json={"text": text}) as resp:
                    if resp.status != 200:
                        continue  # Handle error gracefully
                    audio_data = await resp.read()
                    audio_array = np.frombuffer(audio_data, dtype=np.float32)  # Adjust dtype
                    frame = rtc.AudioFrame(
                        data=audio_array.tobytes(),
                        sample_rate=self.tts.sample_rate,
                        num_channels=self.tts.channels,
                        samples_per_channel=len(audio_array) // self.tts.channels
                    )
                    segment = TTSSegment(
                        text=text,
                        frame=frame,
                        sample_rate=self.tts.sample_rate,
                        num_channels=self.tts.channels
                    )
                    await self.queue.put(segment)

    async def aclose(self):
        """
        Close the stream and clean up.
        """
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

# Make the plugin importable
from .indic_parler_tts import IndicParlerTTS
