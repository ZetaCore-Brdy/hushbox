from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VoiceProfile:
    id: str
    label: str
    description: str
    ffmpeg_filter: str
    target_lufs: float = -16.0
    ceiling_dbtp: float = -1.5


PROFILES: dict[str, VoiceProfile] = {
    "podcast": VoiceProfile(
        id="podcast",
        label="Podcast",
        description="Clean, balanced broadcast voice (-16 LUFS stereo)",
        ffmpeg_filter=(
            "highpass=f=75,"
            "equalizer=f=150:t=q:w=1.0:g=2.0,"
            "equalizer=f=420:t=q:w=1.3:g=-2.5,"
            "equalizer=f=4500:t=q:w=1.2:g=1.0,"
            "acompressor=threshold=-18dB:ratio=1.8:attack=15:release=180:makeup=1"
        ),
        target_lufs=-16.0,
    ),
    "storyteller": VoiceProfile(
        id="storyteller",
        label="Storyteller",
        description="Warm, intimate close-mic tone (-16 LUFS stereo)",
        ffmpeg_filter=(
            "highpass=f=70,"
            "equalizer=f=165:t=q:w=0.9:g=3.0,"
            "equalizer=f=450:t=q:w=1.3:g=-3.0,"
            "equalizer=f=7000:t=q:w=1.5:g=-1.5,"
            "acompressor=threshold=-18dB:ratio=2.0:attack=20:release=240:makeup=1"
        ),
        target_lufs=-16.0,
    ),
    "trailer": VoiceProfile(
        id="trailer",
        label="Trailer Narrator",
        description="Deep chest warmth, crisp presence, cinematic punch (-15 LUFS stereo)",
        ffmpeg_filter=(
            "highpass=f=65,"
            "equalizer=f=115:t=q:w=0.9:g=3.5,"
            "equalizer=f=400:t=q:w=1.2:g=-3.0,"
            "equalizer=f=3200:t=q:w=1.1:g=2.0,"
            "acompressor=threshold=-18dB:ratio=2.4:attack=12:release=160:makeup=1"
        ),
        target_lufs=-15.0,
    ),
    "product_demo": VoiceProfile(
        id="product_demo",
        label="Product Demo",
        description="Crisp, upbeat clarity for laptop and phone speakers (-15 LUFS stereo)",
        ffmpeg_filter=(
            "highpass=f=90,"
            "equalizer=f=160:t=q:w=1.1:g=1.5,"
            "equalizer=f=450:t=q:w=1.3:g=-2.5,"
            "equalizer=f=2800:t=q:w=1.1:g=2.0,"
            "acompressor=threshold=-18dB:ratio=2.0:attack=12:release=140:makeup=1"
        ),
        target_lufs=-15.0,
    ),
}


def get_profile(profile_id: str) -> VoiceProfile:
    if profile_id not in PROFILES:
        raise ValueError(f"Unknown profile '{profile_id}'. Available: {sorted(PROFILES)}")
    return PROFILES[profile_id]
