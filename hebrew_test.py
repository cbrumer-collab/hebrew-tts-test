"""Hebrew TTS test using VoxCPM2."""

import os

import soundfile as sf

from voxcpm import VoxCPM

MODEL_DIR = os.path.join(os.path.dirname(__file__), "pretrained_models", "VoxCPM2")
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "output", "hebrew_test.wav")

HEBREW_TEXT = "שלום, ברוכים הבאים למבחן הקול העברי של VoxCPM2. מדובר בטכנולוגיה חדשנית להמרת טקסט לדיבור."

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
