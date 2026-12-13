# SDK compatibility

Use the same gateway key and model alias regardless of SDK. These examples cover text only. Install pinned SDKs with `uv sync --dev --group sdk`; the SDKs are not production gateway dependencies.

| SDK | Pin | Gateway interface |
| --- | --- | --- |
| OpenAI | `openai==2.8.1` | Bearer auth; `POST /v1/chat/completions`; `chat.completions.create` with or without `stream=True` |
| Anthropic | `anthropic==0.75.0` | `x-api-key`, version `2023-06-01`; `POST /v1/messages`; `messages.create`, `messages.stream` |
| Google GenAI | `google-genai==1.52.0` | Gemini Developer API, not Vertex; `x-goog-api-key`; `POST /v1beta/models/{alias}:generateContent` or `:streamGenerateContent?alt=sse` |

```python
import os

from anthropic import Anthropic
from google import genai
from google.genai import types
from openai import OpenAI

url = "http://127.0.0.1:8000"
key = os.environ["AEGIS_API_KEY"]
messages = [{"role": "user", "content": "Explain gravity briefly."}]

with OpenAI(base_url=f"{url}/v1", api_key=key, max_retries=0) as client:
    answer = client.chat.completions.create(
        model="auto", messages=messages, max_completion_tokens=128
    )
    print(answer.choices[0].message.content)

with Anthropic(base_url=url, api_key=key, max_retries=0) as client:
    with client.messages.stream(
        model="auto", messages=messages, max_tokens=128
    ) as stream:
        print("".join(stream.text_stream))

with genai.Client(
    vertexai=False,
    api_key=key,
    http_options=types.HttpOptions(base_url=url, api_version="v1beta"),
) as client:
    for chunk in client.models.generate_content_stream(
        model="auto",
        contents="Explain gravity briefly.",
        config=types.GenerateContentConfig(max_output_tokens=128),
    ):
        print(chunk.text or "", end="")
```

Supported operations are limited to the described endpoints and fields. Responses API, Files, embeddings, batches, provider-native model enumeration, Vertex authentication, multimodal inputs, schema output, and tool execution are not implemented. The legacy bearer-authenticated `GET /v1/models` lists gateway aliases. Query-string API credentials are rejected; use the SDK's default header credential.

The [compatibility matrix](../benchmarks/results/phase3/compatibility.json) distinguishes SDK parsing with a recording mock upstream from live provider evidence. The tested wire paths and field semantics were checked against the [OpenAI Chat API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create), [Anthropic Messages API](https://platform.claude.com/docs/en/api/messages/create), and [Gemini GenerateContent API](https://ai.google.dev/api/generate-content).
