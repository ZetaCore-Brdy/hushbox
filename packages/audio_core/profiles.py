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
        description="Dry studio tone, boxy-room cut, balanced warmth (-16 LUFS)",
        ffmpeg_filter=(
            "highpass=f=75,"
            "agate=threshold=-38dB:ratio=2.2:attack=10:release=160:range=0.3,"
            "equalizer=f=150:t=q:w=1.0:g=2.5,"
            "equalizer=f=420:t=q:w=1.3:g=-3.0,"
            "equalizer=f=1150:t=q:w=1.5:g=-1.5,"
            "aexciter=level_in=1:level_out=1:amount=1.4:drive=3.0:blend=0:freq=6500:ceil=15000,"
            "deesser=i=0.25:m=0.5:f=0.5:s=o,"
            "acompressor=threshold=-20dB:ratio=2.8:attack=12:release=160:makeup=1.5"
        ),
        target_lufs=-16.0,
    ),
    "storyteller": VoiceProfile(
        id="storyteller",
        label="Storyteller",
        description="Warm close-mic intimacy, drier room, silky highs (-16 LUFS)",
        ffmpeg_filter=(
            "highpass=f=65,"
            "agate=threshold=-36dB:ratio=2.4:attack=12:release=180:range=0.25,"
            "asubboost=dry=0.9:wet=0.18:boost=1.4:decay=0.1:feedback=0.1:cutoff=135:slope=0.5,"
            "equalizer=f=175:t=q:w=1.0:g=3.5,"
            "equalizer=f=450:t=q:w=1.3:g=-3.5,"
            "equalizer=f=1200:t=q:w=1.4:g=-2.0,"
            "aexciter=level_in=1:level_out=1:amount=1.1:drive=2.2:blend=0:freq=7000:ceil=14000,"
            "deesser=i=0.35:m=0.5:f=0.5:s=o,"
            "acompressor=threshold=-22dB:ratio=3.0:attack=20:release=220:makeup=2"
        ),
        target_lufs=-16.0,
    ),
    "trailer": VoiceProfile(
        id="trailer",
        label="Trailer Narrator",
        description="Deep chest sub-boost, dry room scoop, cinematic punch (-14 LUFS)",
        ffmpeg_filter=(
            "highpass=f=55,"
            "agate=threshold=-35dB:ratio=2.8:attack=8:release=140:range=0.2,"
            "asubboost=dry=0.85:wet=0.32:boost=1.8:decay=0.15:feedback=0.15:cutoff=125:slope=0.5,"
            "equalizer=f=115:t=q:w=1.0:g=4.5,"
            "equalizer=f=400:t=q:w=1.2:g=-4.0,"
            "equalizer=f=1100:t=q:w=1.4:g=-2.0,"
            "equalizer=f=3200:t=q:w=1.1:g=2.5,"
            "aexciter=level_in=1:level_out=1:amount=1.8:drive=3.8:blend=0:freq=6000:ceil=15500,"
            "deesser=i=0.35:m=0.5:f=0.5:s=o,"
            "acompressor=threshold=-24dB:ratio=4.5:attack=6:release=130:makeup=3"
        ),
        target_lufs=-14.0,
    ),
    "product_demo": VoiceProfile(
        id="product_demo",
        label="Product Demo",
        description="Crisp broadcast sheen, dry room cut, speaker clarity (-14 LUFS)",
        ffmpeg_filter=(
            "highpass=f=90,"
            "agate=threshold=-37dB:ratio=2.4:attack=8:release=130:range=0.25,"
            "equalizer=f=160:t=q:w=1.1:g=1.5,"
            "equalizer=f=450:t=q:w=1.3:g=-3.5,"
            "equalizer=f=2800:t=q:w=1.1:g=3.0,"
            "aexciter=level_in=1:level_out=1:amount=2.0:drive=3.5:blend=0:freq=6500:ceil=16000,"
            "deesser=i=0.35:m=0.5:f=0.5:s=o,"
            "acompressor=threshold=-20dB:ratio=3.5:attack=8:release=110:makeup=2"
        ),
        target_lufs=-14.0,
    ),
}


def get_profile(profile_id: str) -> VoiceProfile:
    if profile_id not in PROFILES:
        raise ValueError(f"Unknown profile '{profile_id}'. Available: {sorted(PROFILES)}")
    return PROFILES[profile_id]
