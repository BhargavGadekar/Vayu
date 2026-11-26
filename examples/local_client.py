"""Example offline Edge SDK client talking to Vayu-28M via its local OpenAI-compatible API."""

import json
import urllib.request

URL = "http://127.0.0.1:8000/v1/chat/completions"

payload = {
    "messages": [
        {"role": "user", "content": "Why are small language models useful for edge AI?"}
    ],
    "temperature": 0.7,
    "max_tokens": 120,
    "stream": False,
}

req = urllib.request.Request(
    URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

with urllib.request.urlopen(req, timeout=30) as resp:
    data = json.loads(resp.read().decode("utf-8"))
    print("Model:", data["model"])
    print("Reply:", data["choices"][0]["message"]["content"])
    print("Tokens:", data["usage"]["completion_tokens"])
