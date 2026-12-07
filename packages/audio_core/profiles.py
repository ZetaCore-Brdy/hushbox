from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VoiceProfile:
    id: str
    label: str
    description: str
    ffmpeg_filter: str
    target_lufs: float = -16.0
    ceiling_dbtp: float = -1.0


PROFILES: dict[str, VoiceProfile] = {
    "podcast": VoiceProfile(
        id="podcast",
        label="Podcast",
        description="Clean, balanced, natural speech (-16 LUFS)",
        ffmpeg_filter=(
            "highpass=f=80,"
            "acompressor=threshold=-20dB:ratio=2.5:attack=15:release=180:makeup=1.5"
        ),
        target_lufs=-16.0,
    ),
    "storyteller": VoiceProfile(
        id="storyteller",
        label="Storyteller",
        description="Warm, intimate close-mic tone with softer highs (-16 LUFS)",
        ffmpeg_filter=(
            "highpass=f=70,"
            "equalizer=f=180:t=q:w=1.0:g=2.5,"
            "equalizer=f=7000:t=q:w=1.5:g=-1.5,"
            "acompressor=threshold=-22dB:ratio=2.8:attack=25:release=250:makeup=2"
        ),
        target_lufs=-16.0,
    ),
    "trailer": VoiceProfile(
        id="trailer",
        label="Trailer Narrator",
        description="Deep chest warmth, crisp presence, cinematic punch (-14 LUFS)",
        ffmpeg_filter=(
            "highpass=f=60,"
            "equalizer=f=110:t=q:w=1.1:g=4.0,"
            "equalizer=f=350:t=q:w=1.2:g=-2.0,"
            "equalizer=f=3500:t=q:w=1.2:g=2.5,"
            "acompressor=threshold=-24dB:ratio=4.5:attack=8:release=140:makeup=3"
        ),
        target_lufs=-14.0,
    ),
    "product_demo": VoiceProfile(
        id="product_demo",
        label="Product Demo",
        description="Crisp, upbeat clarity tuned for laptop and phone speakers (-14 LUFS)",
        ffmpeg_filter=(
            "highpass=f=100,"
            "equalizer=f=3000:t=q:w=1.2:g=3.0,"
            "equalizer=f=10000:t=q:w=0.9:g=1.5,"
            "acompressor=threshold=-20dB:ratio=3.2:attack=10:release=120:makeup=2"
        ),
        target_lufs=-14.0,
    ),
}


def get_profile(profile_id: str) -> VoiceProfile:
    if profile_id not in PROFILES:
        raise ValueError(f"Unknown profile '{profile_id}'. Available: {sorted(PROFILES)}")
    return PROFILES[profile_id]
