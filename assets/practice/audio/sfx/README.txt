Practice-mode sound effects
===========================

clap.wav is currently sourced from the approved "Correct_answer_audio_files"
chime (dragon-studio-correct-472358.mp3), not a literal hand-clap recording.

To use a real hand-clap, drop in a recording at:

    clap.wav                      (single clip), or
    clap_01.wav, clap_02.wav ...  (variants; one is picked per cycle)

Format (required): RIFF/WAVE, 22,050 Hz, mono, PCM 16-bit little-endian,
peak-normalized to about -1 dBFS, roughly 0.8-1.2 s with a short fade-out.

Convert with:

    ffmpeg -i my_clap.wav -ac 1 -ar 22050 -c:a pcm_s16le clap_01.wav

If clap.wav is missing or corrupt, the app falls back to a synthesized chime.
Keep total assets/practice/audio/ under 400 KB.
