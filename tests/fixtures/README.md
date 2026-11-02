# Test fixtures

Two-second 440Hz synthetic tones, generated with ffmpeg (see the plan). They
exercise the decode paths — stereo→mono, 44.1k/48k→16k — without shipping real
audio. `ffmpeg` is a developer-only dependency; the app does not use it.

Regenerate with:

```bash
ffmpeg -y -f lavfi -i "sine=frequency=440:duration=2" -ar 44100 -ac 2 tests/fixtures/tone.mp3
ffmpeg -y -f lavfi -i "sine=frequency=440:duration=2" -ar 48000 -ac 1 tests/fixtures/tone.wav
ffmpeg -y -f lavfi -i "sine=frequency=440:duration=2" -ar 44100 -ac 2 tests/fixtures/tone.m4a
ffmpeg -y -f lavfi -i "sine=frequency=440:duration=2" -c:a libopus tests/fixtures/tone.opus
```

`tone.opus` additionally covers the Opus path, which routes through
`symphonia-adapter-libopus` rather than a native symphonia codec.

`tone-junk-lead-frame.aac` is a regression fixture for a real phone recording:
the tone as 48kHz stereo ADTS, with the recording's first ADTS frame — nine
bytes, a two-byte payload that is a truncated single-channel element — copied
verbatim in front of it. See `decodes_adts_with_truncated_lead_frame` in
`crates/core/src/decode.rs`. Regenerate with:

```bash
ffmpeg -y -f lavfi -i "sine=frequency=440:duration=2" -ar 48000 -ac 2 -c:a aac -b:a 128k -f adts /tmp/tone48s.aac
{ printf '\xff\xf9\x4c\x80\x01\x3f\xfc\x11\x90'; cat /tmp/tone48s.aac; } > tests/fixtures/tone-junk-lead-frame.aac
```

`jfk.wav` is whisper.cpp's own sample (`samples/jfk.wav`, eleven seconds of a
1961 US presidential address, public domain). It is the only real speech here.
It exists because voice activity detection now runs before whisper: tones and
noise are rejected as non-speech and never reach the decoder, so a test that
needs whisper to actually run — cancellation mid-run, backend reporting,
timestamp mapping — has to feed it speech.

The Silero VAD model is not a fixture: it is bundled into the binary from
`crates/core/assets/ggml-silero-v5.1.2.bin` (whisper.cpp's conversion of
silero-vad v5.1.2, MIT) and written to the model cache at run time.
