import os
from pathlib import Path

APP = Path(__file__).resolve().parent
LOCAL = (APP.parent / "local-assets.json").is_file()
CUSTOM_ICONS = LOCAL and (APP / "models/items23.npz").is_file()
# Default installations keep their existing journal and settings directory.
ICON_DIR = APP / "models" if CUSTOM_ICONS or not LOCAL else APP.parent / "trained"
ART = (ICON_DIR / "items23.npz").is_file()
STORAGE = (
    ("AuctionTrainedIcons" if CUSTOM_ICONS else "AuctionTrainedDefault")
    if LOCAL
    else "AuctionViewerStandalone"
)

DATA_ROOT = Path(os.getenv("AUCTION_DATA_ROOT") or os.getenv("LOCALAPPDATA") or Path.home())
PROFILE = DATA_ROOT / STORAGE
