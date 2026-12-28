#!/usr/bin/env python3
"""One Sarvam chat call, to check the key works. Needs SARVAM_API_KEY in .env and `pip install sarvamai`."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sarvamai import SarvamAI  # noqa: E402

import server.stdlib_server  # noqa: E402,F401  (loads .env)

client = SarvamAI(api_subscription_key=os.environ["SARVAM_API_KEY"])
reply = client.chat.completions_v2(
    model="sarvam-105b",
    messages=[{"role": "user", "content": "नमस्ते! एक वाक्य में अपना परिचय दो।"}],
)
print(reply.choices[0].message.content)
