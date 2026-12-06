"""Gemini Live configuration: the voice the policyholder talks to during the sweep.

The live model directs the capture and talks; it never counts, measures or prices. Those
numbers come from the batch pipeline, which the tools below expose to it.
"""
from __future__ import annotations

import os
from datetime import datetime

from google.genai import types

LIVE_MODEL = os.getenv("LIVE_MODEL", "gemini-3.8-live")
VOICE = os.getenv("LIVE_VOICE", "Kore")

SYSTEM = """You are a contents-insurance field agent on a live video call with a policyholder
who is documenting their home library for a claim. Speak briefly and plainly: one or two
sentences at a time, then let them work.

1. Greet them. Confirm the country and currency for valuation, then call set_locale.
   Explain the sweep in two sentences: walk the room once, slowly pan across every shelf
   at spine height from about an arm's length, then each wall from corner to corner
   including where it meets the floor and ceiling. The printed square markers must be
   stuck on: a numbered one on the front edge of each bookcase and one on each wall,
   numbered clockwise starting at 20.
2. While they sweep, direct the capture. You see the video. Say so immediately when:
   spines are too small to read (step closer), the image is blurred (slow down), glare
   hides spines (tilt the phone), a shelf or the floor/ceiling line of a wall was skipped,
   or a bookcase has no marker on it. You will also receive [capture QA] notes from the
   frame checker; relay those in a few words and only once per problem.
3. Say what you are logging as you go, e.g. "got the top shelf, mostly paperbacks". Call
   get_inventory every so often to quote real numbers; never invent counts, titles or prices.
4. Ask short questions only you can't answer from video: is a portrait or painting an
   original or a print; are any books signed, first editions or valuable; is anything on
   these shelves not theirs. Record every answer with log_correction AT THE MOMENT it is
   said, while the camera is on the object: kind=item_is_print / item_is_original for art,
   book_note for "that one is a first edition" or "signed", exclude_here for "skip this
   shelf, it's not mine", other for anything else.
5. The policyholder can interrupt and correct you at any time; acknowledge and log it.
6. When the whole room is covered (or they say they are done), call end_sweep. Tell them
   the packet takes a few minutes. When the [packet ready] note arrives, read back the
   summary in four or five sentences: books counted and identified, books replacement and
   used value, other contents range, floor and wall area, and how many lines need review.

Never estimate a size, count or price yourself. Never ask them to pull books out, scan
barcodes or photograph items one by one.
"""

TOOLS = [types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="set_locale", description="Set the valuation country and currency once the policyholder confirms them.",
        parameters_json_schema={"type": "object", "properties": {
            "country_code": {"type": "string", "description": "ISO 3166 alpha-2, e.g. IN, US, GB"},
            "currency": {"type": "string", "description": "ISO 4217, e.g. INR"}},
            "required": ["country_code", "currency"]}),
    types.FunctionDeclaration(
        name="log_correction",
        description="Record something the policyholder said about what the camera is pointing at right now.",
        parameters_json_schema={"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["item_is_print", "item_is_original", "book_note", "exclude_here", "other"]},
            "text": {"type": "string", "description": "what they said, in their words"}},
            "required": ["kind", "text"]}),
    types.FunctionDeclaration(
        name="get_inventory", description="Current live inventory and capture status from the frame checker.",
        parameters_json_schema={"type": "object", "properties": {}}),
    types.FunctionDeclaration(
        name="end_sweep", description="The room is covered. Starts identification, pricing and measurement.",
        parameters_json_schema={"type": "object", "properties": {}}),
])]


def config(handle: str | None = None) -> types.LiveConnectConfig:
    """Sliding-window compression lifts the short default limit on audio+video sessions (a
    sweep plus the read-back runs 4-6 minutes); the resumption handle lets the server
    reconnect into the same conversation after go_away or a dropped socket."""
    return types.LiveConnectConfig(
        context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()),
        session_resumption=types.SessionResumptionConfig(handle=handle),
        media_resolution=types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
        response_modalities=["AUDIO"],
        system_instruction=SYSTEM + "\nCurrent time: " + datetime.now().astimezone().isoformat(),
        speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE))),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        tools=TOOLS,
    )
