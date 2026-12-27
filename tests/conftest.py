"""Dummy values for the required settings, so the tests run without a .env file."""

import os

for name in ("LLM_MODEL", "EMBED_MODEL", "WP_BASE_URL"):
    os.environ.setdefault(name, "test")
