import asyncio
import json
import os
import time
import uuid

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY"),
    http_options={"api_version": "v1alpha"},
)

LIVE_MODELS = [
    "gemini-4-live",
    "gemini-3.8-live",
    "gemini-3.8-live-extended-thinking",
    "gemini-3.1-flash-live-preview",
    "gemini-2.5-flash-native-audio-preview-12-2025",
]
THINKING_MODELS = {"gemini-4-live", "gemini-3.8-live-extended-thinking"}
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", 180))
CALL_GRACE = 2.0
EFFORTS = {"low", "medium", "high"}

DEFAULT_SYSTEM = (
    "You are a headless text-only assistant, NOT a voice bot. "
    "Never output conversational filler or verbal acknowledgments. "
    "Output ONLY the final answer or exact code."
)

TOOL_SYSTEM = (
    "You can call the provided functions. When a function is needed to answer, "
    "call it immediately with the required arguments. Do not announce or describe the call, "
    "do not say you are checking, and do not answer from memory in that case."
)

app = FastAPI(title="Gemini Live OpenAI proxy")


def auth(authorization: str | None = Header(default=None)):
    key = os.environ.get("API_KEY")
    if key and authorization != f"Bearer {key}":
        raise HTTPException(401, "invalid api key")


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def error(status: int, message: str, param: str | None = None, code: str | None = None):
    return JSONResponse(
        {"error": {"message": message, "type": "invalid_request_error", "param": param, "code": code}},
        status_code=status,
    )


def build(body: dict):
    system, turns, call_names = [], [], {}
    for m in body.get("messages", []):
        role, txt = m.get("role"), text_of(m.get("content"))
        if role in ("system", "developer"):
            system.append(txt)
        elif role == "assistant":
            lines = [txt] if txt else []
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                call_names[tc["id"]] = fn["name"]
                lines.append(f"[tool call {fn['name']}({fn.get('arguments') or '{}'})]")
            turns.append(types.Content(role="model", parts=[types.Part(text="\n".join(lines))]))
        elif role == "tool":
            name = call_names.get(m["tool_call_id"], "tool")
            turns.append(types.Content(role="user", parts=[types.Part(text=f"[tool result from {name}]\n{txt}")]))
        else:
            turns.append(types.Content(role="user", parts=[types.Part(text=txt)]))

    tools = [t["function"] for t in body.get("tools") or [] if t.get("type") == "function"]
    use_tools = bool(tools) and body.get("tool_choice") != "none"
    system_text = "\n".join(system) or DEFAULT_SYSTEM
    if use_tools:
        system_text += "\n" + TOOL_SYSTEM
    kwargs = dict(
        response_modalities=["AUDIO"],
        output_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction=types.Content(parts=[types.Part(text=system_text)]),
    )
    if use_tools:
        kwargs["tools"] = [types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name=f["name"],
                description=f.get("description"),
                parameters_json_schema=f.get("parameters") or {"type": "object", "properties": {}},
            ) for f in tools
        ])]
    if body["model"] in THINKING_MODELS:
        # gemini-4-live rejects tool calls unless thinking is minimal.
        level = "minimal" if use_tools else (body.get("reasoning_effort") or "low")
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=level)
    if body.get("temperature") is not None:
        kwargs["temperature"] = body["temperature"]
    max_tokens = body.get("max_completion_tokens") or body.get("max_tokens")
    if max_tokens:
        kwargs["max_output_tokens"] = max_tokens
    return types.LiveConnectConfig(**kwargs), turns


async def generate(model, config, turns):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + REQUEST_TIMEOUT
    async with client.aio.live.connect(model=model, config=config) as session:
        await session.send_client_content(turns=turns, turn_complete=True)
        messages = session.receive().__aiter__()
        got_calls = False
        while True:
            wait = min(CALL_GRACE, deadline - loop.time()) if got_calls else deadline - loop.time()
            try:
                msg = await asyncio.wait_for(messages.__anext__(), wait)
            except StopAsyncIteration:
                return
            except asyncio.TimeoutError:
                if got_calls:
                    return
                raise
            if msg.tool_call:
                got_calls = True
                for fc in msg.tool_call.function_calls:
                    yield "tool", fc
                continue
            sc = msg.server_content
            if not sc:
                continue
            if sc.model_turn:
                for part in sc.model_turn.parts:
                    if part.text and not part.text.startswith("<audio>"):
                        yield "text", part.text
            if sc.output_transcription and sc.output_transcription.text:
                yield "text", sc.output_transcription.text
            status = getattr(sc, "interaction_status", None)
            if status in ("IDLE", types.InteractionStatus.IDLE):
                return
            if sc.turn_complete and not got_calls and status not in ("IN_PROGRESS", types.InteractionStatus.IN_PROGRESS):
                return


def tool_call_json(fc, index=None):
    d = {
        "id": fc.id or f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {"name": fc.name, "arguments": json.dumps(fc.args or {})},
    }
    if index is not None:
        d["index"] = index
    return d


def chunk(cid, created, model, delta, finish=None):
    return "data: " + json.dumps({
        "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }) + "\n\n"


@app.get("/v1/models", dependencies=[Depends(auth)])
async def list_models():
    now = int(time.time())
    return {"object": "list", "data": [
        {"id": m, "object": "model", "created": now, "owned_by": "google"} for m in LIVE_MODELS
    ]}


@app.post("/v1/chat/completions", dependencies=[Depends(auth)])
async def chat(body: dict):
    model = body.get("model")
    if model not in LIVE_MODELS:
        return error(404, f"The model `{model}` does not exist.", "model", "model_not_found")
    if not body.get("messages"):
        return error(400, "'messages' is required.", "messages")
    effort = body.get("reasoning_effort")
    if effort is not None:
        if model not in THINKING_MODELS:
            return error(400, "Unsupported parameter: 'reasoning_effort' is not supported with this model.",
                         "reasoning_effort", "unsupported_parameter")
        if effort not in EFFORTS:
            return error(400, f"Invalid value: '{effort}'. Supported values are: 'low', 'medium', 'high'.",
                         "reasoning_effort", "invalid_value")
    if body.get("tools") and model == "gemini-3.8-live-extended-thinking":
        return error(400, "Unsupported parameter: 'tools' is not supported with this model.",
                     "tools", "unsupported_parameter")

    config, turns = build(body)
    cid, created = f"chatcmpl-{uuid.uuid4().hex}", int(time.time())

    if body.get("stream"):
        async def sse():
            yield chunk(cid, created, model, {"role": "assistant", "content": ""})
            finish, n = "stop", 0
            try:
                async for kind, v in generate(model, config, turns):
                    if kind == "text":
                        yield chunk(cid, created, model, {"content": v})
                    else:
                        finish = "tool_calls"
                        yield chunk(cid, created, model, {"tool_calls": [tool_call_json(v, n)]})
                        n += 1
            except Exception as e:
                yield "data: " + json.dumps({"error": {"message": str(e), "type": "server_error"}}) + "\n\n"
            yield chunk(cid, created, model, {}, finish)
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")

    try:
        items = [x async for x in generate(model, config, turns)]
    except Exception as e:
        return JSONResponse({"error": {"message": str(e), "type": "server_error"}}, status_code=502)
    text = "".join(v for k, v in items if k == "text")
    calls = [tool_call_json(v) for k, v in items if k == "tool"]
    message = {"role": "assistant", "content": None if calls else text or None}
    if calls:
        message["tool_calls"] = calls
    return {
        "id": cid, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
