# gem-live-text

A lightweight OpenAI-compatible API wrapper for Gemini Live models. It creates an OpenAI-compatible API to send text and get text back from models that are normally audio-only, by using the Live API's output transcription.

## Supported models

- `gemini-4-live`
- `gemini-3.8-live`
- `gemini-3.8-live-extended-thinking`
- `gemini-3.1-flash-live-preview`
- `gemini-2.5-flash-native-audio-preview-12-2025`

`reasoning_effort` (`low`, `medium`, `high`) is only accepted by `gemini-4-live` and `gemini-3.8-live-extended-thinking`. Other models return a 400 `unsupported_parameter` error.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```
GEMINI_API_KEY=your-key
# optional: require this bearer token on requests
API_KEY=
# optional: default 8000
PORT=8000
# optional: max seconds per request, default 180
REQUEST_TIMEOUT=180
```

Run:

```bash
python main.py
```

## Usage

```bash
curl localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemini-3.8-live","messages":[{"role":"user","content":"hello"}]}'
```

With the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="anything")
r = client.chat.completions.create(
    model="gemini-3.8-live-extended-thinking",
    reasoning_effort="low",
    messages=[{"role": "user", "content": "make a simple example python script"}],
)
print(r.choices[0].message.content)
```

## Endpoints

- `GET /v1/models`
- `POST /v1/chat/completions` (supports `stream`, `temperature`, `max_tokens`, `max_completion_tokens`, `reasoning_effort`)

## Limitations

- Text input and output only. Function tools are supported; images and audio are not.
- Token usage is always reported as 0.
## License

MIT
