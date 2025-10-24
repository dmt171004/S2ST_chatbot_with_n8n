"""Simple wrapper around webrtcvad for detecting speech regions in a WAV file.

This provides a function `get_speech_regions(wav_path)` which returns a list of
(start_sec, end_sec) tuples for voiced segments. It expects 16 kHz, 16-bit PCM, mono WAVs.
"""

import contextlib
import wave
from typing import List, Tuple

import webrtcvad


def read_wave(path: str):
	"""Read a .wav file and return (pcm_bytes, sample_rate).

	Only supports 16-bit PCM WAV files.
	"""
	with contextlib.closing(wave.open(path, "rb")) as wf:
		num_channels = wf.getnchannels()
		sample_width = wf.getsampwidth()
		sample_rate = wf.getframerate()
		if sample_width != 2:
			raise ValueError("Only 16-bit WAV files supported")
		if num_channels != 1:
			raise ValueError("Only mono WAV files supported")
		pcm_data = wf.readframes(wf.getnframes())
		return pcm_data, sample_rate


class Frame(object):
	def __init__(self, bytes, timestamp, duration):
		self.bytes = bytes
		self.timestamp = timestamp
		self.duration = duration


def frame_generator(frame_duration_ms: int, audio: bytes, sample_rate: int):
	n = int(sample_rate * (frame_duration_ms / 1000.0) * 2)  # 2 bytes/sample
	offset = 0
	timestamp = 0.0
	duration = (float(n) / (2 * sample_rate))
	while offset + n <= len(audio):
		yield Frame(audio[offset : offset + n], timestamp, duration)
		timestamp += duration
		offset += n


def vad_collector(sample_rate: int, frame_duration_ms: int, padding_duration_ms: int, vad, frames):
	"""Yield voiced segments as (start, end) seconds."""
	num_padding_frames = int(padding_duration_ms / frame_duration_ms)
	import collections

	ring_buffer = collections.deque(maxlen=num_padding_frames)
	triggered = False
	voiced_frames = []
	start_time = 0.0

	for frame in frames:
		is_speech = vad.is_speech(frame.bytes, sample_rate)

		if not triggered:
			ring_buffer.append((frame, is_speech))
			num_voiced = len([f for f, speech in ring_buffer if speech])
			if num_voiced > 0.9 * ring_buffer.maxlen:
				triggered = True
				start_time = ring_buffer[0][0].timestamp
				voiced_frames.extend([f for f, s in ring_buffer])
				ring_buffer.clear()
		else:
			voiced_frames.append(frame)
			ring_buffer.append((frame, is_speech))
			num_unvoiced = len([f for f, speech in ring_buffer if not speech])
			if num_unvoiced > 0.9 * ring_buffer.maxlen:
				end_time = frame.timestamp + frame.duration
				yield start_time, end_time
				triggered = False
				ring_buffer.clear()
				voiced_frames = []

	if triggered:
		end_time = voiced_frames[-1].timestamp + voiced_frames[-1].duration
		yield start_time, end_time


def get_speech_regions(wav_path: str, aggressiveness: int = 2) -> List[Tuple[float, float]]:
	audio, sample_rate = read_wave(wav_path)
	vad = webrtcvad.Vad(aggressiveness)
	frames = list(frame_generator(30, audio, sample_rate))
	segments = list(vad_collector(sample_rate, 30, 300, vad, frames))
	return segments


if __name__ == "__main__":
	import sys

	if len(sys.argv) < 2:
		print("usage: vad.py file.wav")
		sys.exit(1)
	segs = get_speech_regions(sys.argv[1])
	for s, e in segs:
		print(f"{s:.2f}-{e:.2f}")
