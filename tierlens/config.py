from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets" / "pokemon"
DEFAULT_INDEX = ROOT / "data" / "index"
METADATA_DIR = ROOT / "data" / "metadata"
CARD_SIZE = (630, 880)
TIERS = (
    "Common", "Uncommon", "Rare", "Double Rare", "Ultra Rare",
    "Illustration Rare", "Special Illustration Rare", "Hyper Rare",
)
# Explicit allowlist: older eras, promos and special rarity systems are not
# silently treated as supported. Unsupported rarities within these sets are
# retained as reference records so a match can report 'out of scope'.
SETS = {
    "scarlet-violet": "sv1", "paldea-evolved": "sv2",
    "obsidian-flames": "sv3", "151": "sv3pt5", "paradox-rift": "sv4",
    "temporal-forces": "sv5", "twilight-masquerade": "sv6",
    "shrouded-fable": "sv6pt5", "stellar-crown": "sv7",
    "surging-sparks": "sv8", "journey-together": "sv9",
    "destined-rivals": "sv10", "chaos-rising": "me4",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
