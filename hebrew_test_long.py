"""Longer Hebrew TTS test using VoxCPM2."""

import os

import soundfile as sf

from voxcpm import VoxCPM

MODEL_DIR = os.path.join(os.path.dirname(__file__), "pretrained_models", "VoxCPM2")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "output", "hebrew_test_long.wav")

HEBREW_TEXT = """אנחנו פותחים את המפגש הזה במטרה ברורה.
המטרה פשוטה, אך התהליך דורש תשומת לב.

אף שהמצב התפתח עם הזמן, עלינו להמשיך לבחון כל שלב בקפידה לפני קבלת החלטה סופית.

היו הזדמנויות שהוחמצו, סדרי עדיפויות לא ברורים, תגובות מאוחרות וטעויות שניתן היה למנוע.

חלק מהפעולות היו הכרחיות — אחרות היו ניתנות למניעה.

איננו כאן רק כדי להתבונן.
אנחנו כאן כדי לפעול באחריות.

כאשר אנו שוקלים את ההקשר המלא של מה שהתרחש בשנים האחרונות, מתברר כי נדרשים מאמץ מתמשך, משמעת וסבלנות כדי להשיג תוצאות מתמשכות.

זה חשוב.

עיינו בדוח שהוכן על ידי Michael Anderson והוצג בוושינגטון.

נמשיך בזהירות ובשיקול דעת."""


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    model = VoxCPM.from_pretrained(
        MODEL_DIR,
        load_denoiser=False,
        device="cpu",
    )

    wav = model.generate(
        text=HEBREW_TEXT,
        cfg_value=2.0,
        inference_timesteps=10,
        seed=42,
    )

    sf.write(OUTPUT_PATH, wav, model.tts_model.sample_rate)
    print(f"saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
