import logging
import os
import shutil
from appdirs import user_config_dir, user_data_dir

logger = logging.getLogger(__name__)

# Define the application name
APP_NAME = "StockTrackerCLI"
APP_AUTHOR = "Chukwuebuka Ezeokeke"

# Get the platform-specific config and data directories
# We've removed APP_AUTHOR to standardize paths, but we check for old paths to migrate data.
NEW_CONFIG_DIR = user_config_dir(APP_NAME)
NEW_DATA_DIR = user_data_dir(APP_NAME)
OLD_CONFIG_DIR = user_config_dir(APP_NAME, APP_AUTHOR)
OLD_DATA_DIR = user_data_dir(APP_NAME, APP_AUTHOR)

def migrate_directory(old_dir, new_dir):
    """Copy files from old_dir into new_dir without overwriting existing ones."""
    if not os.path.isdir(old_dir) or os.path.abspath(old_dir) == os.path.abspath(new_dir):
        return False
    migrated = False
    try:
        os.makedirs(new_dir, exist_ok=True)
        for root, _dirs, files in os.walk(old_dir):
            rel = os.path.relpath(root, old_dir)
            target_root = new_dir if rel == "." else os.path.join(new_dir, rel)
            os.makedirs(target_root, exist_ok=True)
            for name in files:
                src = os.path.join(root, name)
                dst = os.path.join(target_root, name)
                if os.path.exists(dst):
                    continue
                shutil.copy2(src, dst)
                migrated = True
    except OSError:
        logger.exception("Could not migrate %s to %s", old_dir, new_dir)
        return migrated
    if migrated:
        shutil.rmtree(old_dir, ignore_errors=True)
    return migrated

# Perform migration if needed
migrate_directory(OLD_CONFIG_DIR, NEW_CONFIG_DIR)
migrate_directory(OLD_DATA_DIR, NEW_DATA_DIR)

# Final resolved directories
CONFIG_DIR = NEW_CONFIG_DIR
DATA_DIR = NEW_DATA_DIR

# Ensure the directories exist
os.makedirs(CONFIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Define the full paths to your files
CONFIG_PATH = os.path.join(CONFIG_DIR, "config.json")
POSITIONS_PATH = os.path.join(DATA_DIR, "positions.json")
CACHE_PATH = os.path.join(DATA_DIR, "cache.json")
HISTORY_PATH = os.path.join(DATA_DIR, "history.json")
ALERTS_PATH = os.path.join(DATA_DIR, "alerts.json")
WATCHLIST_PATH = os.path.join(DATA_DIR, "watchlist.json")
