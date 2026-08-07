"""Longer Hebrew TTS test using VoxCPM2.

Generated sentence-by-sentence (rather than as one long pass) and stitched
together with silence gaps. VoxCPM2's autoregressive decoder speeds up its
speaking rate on long single-shot generations; keeping each generation call
short (similar in length to hebrew_test.py) keeps the pacing consistent with
that shorter clip.

Without voice conditioning, each generate() call samples its own random
speaker, so per-sentence generation produced a different voice (and
different audio quality) per line. To keep one consistent voice and quality
throughout, every chunk is cloned from a reference audio. The bundled
VoxCPM/examples/reference_speaker.wav turned out to have an unusually high
pitch and produced a fast, "Donald Duck"-like clone, so instead every chunk
is cloned from hebrew_test.py's own output, whose tonality, speed, and
delivery were already good.
"""

import os

import numpy as np
import soundfile as sf

from voxcpm import VoxCPM

MODEL_DIR = os.path.join(os.path.dirname(__file__), "pretrained_models", "VoxCPM2")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "output", "hebrew_test_long.wav")
REFERENCE_WAV = os.path.join(os.path.dirname(__file__), "output", "hebrew_test.wav")

LINE_PAUSE_SEC = 0.35
PARAGRAPH_PAUSE_SEC = 0.7

# Each inner list is a paragraph; each string within it is spoken as its own
# utterance, separated by LINE_PAUSE_SEC. Paragraphs are separated by
# PARAGRAPH_PAUSE_SEC.
PARAGRAPHS = [
    [
        "אנחנו פותחים את המפגש הזה במטרה ברורה.",
        "המטרה פשוטה, אך התהליך דורש תשומת לב.",
    ],
    [
        "אף שהמצב התפתח עם הזמן, עלינו להמשיך לבחון כל שלב בקפידה לפני קבלת החלטה סופית.",
    ],
    [
        "היו הזדמנויות שהוחמצו, סדרי עדיפויות לא ברורים, תגובות מאוחרות וטעויות שניתן היה למנוע.",
    ],
    [
        "חלק מהפעולות היו הכרחיות — אחרות היו ניתנות למניעה.",
    ],
    [
        "איננו כאן רק כדי להתבונן.",
        "אנחנו כאן כדי לפעול באחריות.",
    ],
    [
        "כאשר אנו שוקלים את ההקשר המלא של מה שהתרחש בשנים האחרונות,",
        "מתברר כי נדרשים מאמץ מתמשך, משמעת וסבלנות כדי להשיג תוצאות מתמשכות.",
    ],
    [
        "זה חשוב.",
    ],
    [
        "עיינו בדוח שהוכן על ידי Michael Anderson והוצג בוושינגטון.",
    ],
    [
        "נמשיך בזהירות ובשיקול דעת.",
    ],
]


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    model = VoxCPM.from_pretrained(
        MODEL_DIR,
        load_denoiser=False,
        device="cpu",
    )

    sample_rate = model.tts_model.sample_rate
    line_gap = np.zeros(int(LINE_PAUSE_SEC * sample_rate), dtype=np.float32)
    paragraph_gap = np.zeros(int(PARAGRAPH_PAUSE_SEC * sample_rate), dtype=np.float32)

    chunks = []
    seed = 42
    for p_idx, paragraph in enumerate(PARAGRAPHS):
        if p_idx > 0:
            chunks.append(paragraph_gap)
        for l_idx, line in enumerate(paragraph):
            if l_idx > 0:
                chunks.append(line_gap)
            wav = model.generate(
                text=line,
                reference_wav_path=REFERENCE_WAV,
                cfg_value=2.0,
                inference_timesteps=10,
                seed=seed,
            )
            chunks.append(wav)
            seed += 1

    full_wav = np.concatenate(chunks)
    sf.write(OUTPUT_PATH, full_wav, sample_rate)
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
