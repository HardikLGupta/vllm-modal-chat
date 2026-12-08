"""Server settings, read from environment variables so a deployment can change them without code."""

import os

IDLE_TIMEOUT_S = int(os.environ.get("IDLE_TIMEOUT_S", "600"))     # stop a GPU after 10 minutes without a message
MAX_LIFETIME_S = int(os.environ.get("MAX_LIFETIME_S", "3600"))    # hard limit, enforced by Modal itself
MAX_SESSIONS = int(os.environ.get("MAX_SESSIONS", "20"))          # GPUs starting or running at once
COOKIE_SECURE = os.environ.get("COOKIE_SECURE", "true") == "true" # set to false only for local testing over http
