import asyncio
import json
from collections.abc import Mapping
from contextlib import nullcontext
from io import BytesIO
from queue import Queue
from typing import cast
from unittest.mock import MagicMock, patch

import httpx
import pytest

import litellm
from litellm.litellm_core_utils.health_check_helpers import HealthCheckHelpers
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.dashscope.audio_transcription.handler import DashScopeAudioTranscriptionHandler
from litellm.llms.dashscope.audio_transcription.transformation import (
    DashScopeAudioTranscriptionConfig,
)
from litellm.llms.dashscope.common_utils import DashScopeError
from litellm.types.utils import TranscriptionResponse
from litellm.utils import ProviderConfigManager


FILE_TRANSCRIPTION_MODEL = "qwen-audio-3.0-asr-flash-filetrans"


@pytest.mark.parametrize(
    ("model", "url"),
    [
        ("qwen-audio-3.1-asr-flash-streaming", "wss://example.com/api-ws/v1/inference"),
        ("future-asr-pro-streaming", "wss://example.com/api-ws/v1/inference"),
        ("future-asr-pro-filetrans", "https://example.com/api/v1/services/audio/asr/transcription"),
        ("qwen-audio-3.1-asr-flash", "https://example.com/api/v1/services/aigc/multimodal-generation/generation"),
        ("other-tts-streaming", "https://example.com/api/v1/services/aigc/multimodal-generation/generation"),
    ],
)
def test_dashscope_asr_url(model: str, url: str) -> None:
    config = DashScopeAudioTranscriptionConfig()
    assert config.get_complete_url("https://example.com/compatible-mode/v1", None, model, {}, {}) == url


def test_dashscope_synchronous_asr_transformation_and_duration() -> None:
    config = DashScopeAudioTranscriptionConfig()
    request = config.transform_audio_transcription_request(
        model="qwen-audio-3.0-asr-flash",
        audio_file=("sample.wav", b"RIFF-audio"),
        optional_params={"language_hints": ["zh"]},
        litellm_params={},
    )
    response = config.transform_audio_transcription_response(
        httpx.Response(
            200,
            json={
                "request_id": "asr-request",
                "output": {"choices": [{"message": {"content": [{"text": "你好"}]}}]},
                "usage": {"duration": 2.5},
            },
        )
    )

    assert request.data["input"]["messages"][0]["content"][0]["input_audio"]["data"].startswith(
        "data:audio/wav;base64,"
    )
    assert response.text == "你好"
    assert response._hidden_params["audio_transcription_duration"] == 2.5


def test_dashscope_filetrans_request_and_polling() -> None:
    requests: list[tuple[str, str, object]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        requests.append((request.method, str(request.url), body))
        if request.method == "POST":
            return httpx.Response(200, json={"output": {"task_id": "file-task"}})
        if request.url.host == "cdn.example.com":
            return httpx.Response(200, json={"transcripts": [{"text": "第一段"}, {"text": "第二段"}]})
        return httpx.Response(
            200,
            json={
                "output": {
                    "task_status": "SUCCEEDED",
                    "results": [{"transcription_url": "https://cdn.example.com/result.json"}],
                },
                "usage": {"duration": 12.5},
            },
        )

    handler = DashScopeAudioTranscriptionHandler(sync_sleep=lambda _: None)
    result = handler.audio_transcriptions(
        model=FILE_TRANSCRIPTION_MODEL,
        audio_file=("unused.wav", b""),
        optional_params={"extra_body": {"file_url": "https://example.com/audio.wav", "polling_interval": 0}},
        litellm_params={},
        model_response=TranscriptionResponse(),
        timeout=10,
        max_retries=0,
        logging_obj=MagicMock(),
        api_key="sk-test",
        api_base="https://dashscope.example.com/api/v1",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
    )

    assert isinstance(result, TranscriptionResponse)
    assert result.text == "第一段\n第二段"
    assert result._hidden_params["audio_transcription_duration"] == 12.5
    assert requests[0] == (
        "POST",
        "https://dashscope.example.com/api/v1/services/audio/asr/transcription",
        {
            "model": FILE_TRANSCRIPTION_MODEL,
            "input": {"file_urls": ["https://example.com/audio.wav"]},
            "parameters": {},
        },
    )
    assert requests[1][1] == "https://dashscope.example.com/api/v1/tasks/file-task"
    assert requests[2][1] == "https://cdn.example.com/result.json"


def test_litellm_transcription_dispatches_dashscope_filetrans() -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content)
            assert body["input"] == {"file_urls": ["https://example.com/audio.wav"]}
            return httpx.Response(200, json={"output": {"task_id": "public-task"}})
        if request.url.host == "cdn.example.com":
            return httpx.Response(200, json={"transcripts": [{"text": "公开调用成功"}]})
        return httpx.Response(
            200,
            json={
                "output": {
                    "task_status": "SUCCEEDED",
                    "results": [{"transcription_url": "https://cdn.example.com/public.json"}],
                },
                "usage": {"duration": 3.0},
            },
        )

    result = litellm.transcription(
        model=f"dashscope/{FILE_TRANSCRIPTION_MODEL}",
        file=("unused.wav", b""),
        api_key="sk-test",
        api_base="https://dashscope.example.com/api/v1",
        client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(respond))),
        extra_body={"file_url": "https://example.com/audio.wav", "polling_interval": 0},
    )

    assert isinstance(result, TranscriptionResponse)
    assert result.text == "公开调用成功"
    assert result._hidden_params["audio_transcription_duration"] == 3.0


def test_dashscope_filetrans_rejects_multiple_urls() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        DashScopeAudioTranscriptionConfig().transform_audio_transcription_request(
            model=FILE_TRANSCRIPTION_MODEL,
            audio_file=("unused.wav", b""),
            optional_params={"extra_body": {"file_urls": ["one.wav", "two.wav"]}},
            litellm_params={},
        )


class _SyncWebSocket:
    def __init__(self, messages: list[str | bytes]) -> None:
        self.messages = iter(messages)
        self.pending: Queue[str | bytes] = Queue(maxsize=1)
        self.sent: list[str | bytes] = []

    def send(self, message: str | bytes) -> None:
        self.sent.append(message)
        self.pending.put(next(self.messages), timeout=2)

    def recv(self, timeout: float | None = None) -> str | bytes:
        return self.pending.get(timeout=2)


@pytest.mark.parametrize("model", ["qwen-audio-3.0-asr-flash-streaming", "qwen-audio-3.1-asr-flash-streaming"])
def test_dashscope_streaming_asr_collects_audio_results_and_duration(model: str) -> None:
    websocket = _SyncWebSocket(
        [
            json.dumps({"header": {"event": "task-started"}, "payload": {}}),
            json.dumps(
                {
                    "header": {"event": "result-generated"},
                    "payload": {
                        "output": {"sentence": {"sentence_id": 1, "text": "你"}},
                        "usage": {"duration": 0.5},
                    },
                }
            ),
            json.dumps(
                {
                    "header": {"event": "result-generated"},
                    "payload": {
                        "output": {"sentence": {"sentence_id": 2, "text": "好"}},
                        "usage": {"duration": 1.25},
                    },
                }
            ),
            json.dumps({"header": {"event": "task-finished"}, "payload": {}}),
        ]
    )
    with patch("websockets.sync.client.connect", return_value=nullcontext(websocket)) as connect:
        result = litellm.transcription(
            model=f"dashscope/{model}",
            file=("sample.wav", b"abcd"),
            extra_body={"chunk_size": 2, "chunk_interval": 0},
            api_key="sk-test",
            api_base="https://dashscope.example.com/api/v1",
            client=HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(400)))),
        )

    assert connect.call_args.args[0] == "wss://dashscope.example.com/api-ws/v1/inference"
    assert json.loads(cast(str, websocket.sent[0]))["payload"]["model"] == model
    assert isinstance(result, TranscriptionResponse)
    assert result.text == "你好"
    assert result._hidden_params["audio_transcription_duration"] == 1.25
    assert websocket.sent[1:3] == [b"ab", b"cd"]
    assert json.loads(cast(str, websocket.sent[-1]))["header"]["action"] == "finish-task"


def test_dashscope_audio_transcription_registration() -> None:
    config = ProviderConfigManager.get_provider_audio_transcription_config(
        model="qwen-audio-3.0-asr-flash",
        provider=litellm.LlmProviders.DASHSCOPE,
    )
    assert isinstance(config, DashScopeAudioTranscriptionConfig)


class _AsyncWebSocket:
    def __init__(self, failure: str = "") -> None:
        self.failure = failure
        self.pending: asyncio.Queue[str] = asyncio.Queue(maxsize=1)
        self.count = 0
        self.reading = asyncio.Event()
        self.finished = False

    async def send(self, message: str | bytes) -> None:
        if isinstance(message, str):
            self.finished = cast(str, json.loads(message)["header"]["action"]) == "finish-task"
            if self.finished and self.failure == "timeout":
                return
            event = "task-finished" if self.finished else "task-started"
            await self.pending.put(json.dumps({"header": {"event": event}}))
            return
        self.count += 1
        if self.failure == "send":
            raise OSError("send failed")
        if self.failure == "receive":
            await self.pending.put(json.dumps({"header": {"event": "task-failed", "error_message": "invalid audio"}}))
            return
        sentence = {"sentence_id": 1, "text": str(self.count)}
        await self.pending.put(
            json.dumps(
                {
                    "header": {"event": "result-generated"},
                    "payload": {"output": {"sentence": sentence}, "usage": {"duration": self.count}},
                }
            )
        )

    async def recv(self, decode: bool | None = None) -> str:
        self.reading.set()
        try:
            return await self.pending.get()
        finally:
            self.reading.clear()


async def _transcribe(socket: _AsyncWebSocket) -> TranscriptionResponse:
    def connect(
        uri: str, *, additional_headers: Mapping[str, str], open_timeout: float | None
    ) -> nullcontext[_AsyncWebSocket]:
        return nullcontext(socket)

    handler = DashScopeAudioTranscriptionHandler(async_connector=connect)
    response = handler.audio_transcriptions(
        model="qwen-audio-3.1-asr-flash-streaming",
        audio_file=("sample.wav", bytes(3200 * 100)),
        optional_params={"chunk_interval": 0},
        litellm_params={},
        model_response=TranscriptionResponse(),
        timeout=0.5,
        max_retries=0,
        logging_obj=MagicMock(),
        api_key="sk-test",
        api_base=None,
        atranscription=True,
    )
    assert not isinstance(response, TranscriptionResponse)
    return await response


@pytest.mark.asyncio
async def test_streaming_asr_drains_interim_results_while_uploading() -> None:
    socket = _AsyncWebSocket()
    result = await asyncio.wait_for(_transcribe(socket), 3)
    assert socket.finished
    assert result.text == "100"
    assert socket.count == 100


@pytest.mark.asyncio
async def test_streaming_asr_stops_upload_on_provider_failure() -> None:
    socket = _AsyncWebSocket("receive")
    with pytest.raises(DashScopeError, match="invalid audio"):
        await asyncio.wait_for(_transcribe(socket), 3)
    assert socket.count < 100
    assert not socket.finished


@pytest.mark.asyncio
async def test_streaming_asr_stops_reader_on_send_failure() -> None:
    socket = _AsyncWebSocket("send")
    with pytest.raises(OSError, match="send failed"):
        await asyncio.wait_for(_transcribe(socket), 3)
    assert not socket.reading.is_set()


@pytest.mark.asyncio
async def test_streaming_asr_times_out_waiting_for_final_event() -> None:
    socket = _AsyncWebSocket("timeout")
    with pytest.raises(asyncio.TimeoutError):
        await _transcribe(socket)
    assert socket.finished
    assert not socket.reading.is_set()


@pytest.mark.asyncio
async def test_streaming_asr_cancellation_stops_both_tasks() -> None:
    socket = _AsyncWebSocket()
    task = asyncio.create_task(_transcribe(socket))
    await asyncio.wait_for(socket.reading.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not socket.reading.is_set()
    assert not socket.finished


FILETRANS_31 = "qwen-audio-3.1-asr-flash-filetrans"


def _policy_response(host: str = "https://bucket.oss-cn-beijing.aliyuncs.com") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "data": {
                "upload_host": host,
                "upload_dir": "dashscope-instant/test",
                "oss_access_key_id": "temporary-id",
                "signature": "signed",
                "policy": "policy-data",
                "x_oss_object_acl": "private",
                "x_oss_forbid_overwrite": "true",
            }
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["health", "multipart", "sync", "sync_client"])
async def test_filetrans_local_audio(source: str) -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/api/v1/uploads":
            assert request.method == "GET"
            assert request.headers["Authorization"] == "Bearer sk-test"
            assert dict(request.url.params) == {"action": "getPolicy", "model": FILETRANS_31}
            return _policy_response()
        if request.url.host == "bucket.oss-cn-beijing.aliyuncs.com":
            assert "Authorization" not in request.headers
            assert request.headers["content-type"].startswith("multipart/form-data")
            assert b"RIFF" in request.content and b"secret.wav" not in request.content
            assert b'name="Signature"\r\n\r\nsigned' in request.content
            assert request.content.rfind(b'name="file"') > request.content.index(b'name="key"')
            return httpx.Response(200)
        if request.method == "POST":
            body = json.loads(request.content)
            (url,) = body["input"]["file_urls"]
            assert url.startswith("oss://dashscope-instant/test/") and url.endswith(".wav")
            assert url[6:].encode() in requests[1].content
            assert request.headers["X-DashScope-OssResourceResolve"] == request.headers["X-DashScope-Async"] == "enable"
            assert body["parameters"] == (
                {"diarization_enabled": True, "speaker_count": 2} if source == "multipart" else {}
            )
            return httpx.Response(200, json={"output": {"task_id": "task"}})
        if request.url.path == "/api/v1/tasks/task":
            return httpx.Response(
                200,
                json={
                    "output": {
                        "task_status": "SUCCEEDED",
                        "results": [{"transcription_url": "https://cdn.example.com/result.json"}],
                    }
                },
            )
        assert request.url.host == "cdn.example.com" and "Authorization" not in request.headers
        sentences = (
            [
                {"begin_time": 0, "end_time": 1250, "speaker_id": 0, "text": "你好"},
                {"begin_time": 1250, "end_time": 2300, "speaker_id": 1, "text": "再见"},
            ]
            if source == "multipart"
            else []
        )
        return httpx.Response(200, json={"transcripts": [{"text": "你好再见", "sentences": sentences}]})

    model = f"dashscope/{FILETRANS_31}"
    if source == "sync_client":
        with httpx.Client(transport=httpx.MockTransport(respond)) as sync_client:
            handler = HTTPHandler(client=sync_client)
            result = litellm.transcription(model=model, file=("secret.wav", b"RIFF"), api_key="sk-test", client=handler)
            assert not sync_client.is_closed
    elif source == "sync":
        with patch.object(HTTPHandler, "_create_sync_transport", return_value=httpx.MockTransport(respond)):
            result = litellm.transcription(model=model, file=("secret.wav", b"RIFF"), api_key="sk-test")
    else:

        async def respond_async(request: httpx.Request) -> httpx.Response:
            await asyncio.sleep(0)
            assert not client.is_closed
            return respond(request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
            with patch.object(AsyncHTTPHandler, "create_client", return_value=client):
                if source == "health":
                    handlers = HealthCheckHelpers.get_mode_handlers(
                        model, "dashscope", {"model": model, "api_key": "sk-test"}
                    )
                    result = await handlers["audio_transcription"]()
                else:
                    audio = BytesIO(b"RIFF")
                    audio.name = "secret.wav"
                    result = await litellm.atranscription(
                        model=model, file=audio, api_key="sk-test", diarization_enabled="true", speaker_count="2"
                    )
    assert len(requests) == 5
    assert isinstance(result, TranscriptionResponse)
    assert result.text == "你好再见"
    if source == "multipart":
        assert result.model_dump()["segments"] == [
            {"id": 0, "start": 0, "end": 1.25, "speaker_id": 0, "text": "你好"},
            {"id": 1, "start": 1.25, "end": 2.3, "speaker_id": 1, "text": "再见"},
        ]
    else:
        assert "segments" not in result.model_dump()


@pytest.mark.parametrize("failure", ["policy", "host", "upload"])
def test_filetrans_stops_before_task_on_upload_failure(failure: str) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            if failure == "policy":
                return httpx.Response(403, text="sensitive")
            if failure == "host":
                return _policy_response("https://example.com")
            return _policy_response()
        assert failure == "upload" and request.url.host == "bucket.oss-cn-beijing.aliyuncs.com"
        return httpx.Response(403, text="sensitive")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client, pytest.raises(DashScopeError) as exc:
        DashScopeAudioTranscriptionHandler().audio_transcriptions(
            model=FILETRANS_31,
            audio_file=("test.wav", b"RIFF"),
            optional_params={},
            litellm_params={},
            model_response=TranscriptionResponse(),
            timeout=10,
            max_retries=0,
            logging_obj=MagicMock(),
            api_key="sk-test",
            api_base=None,
            client=HTTPHandler(client=client),
        )
    assert "sensitive" not in str(exc.value)


@pytest.mark.parametrize("enabled,count", [("invalid", None), ("false", "2"), (True, "1"), (True, "101")])
def test_filetrans_invalid_diarization(enabled: str | bool, count: str | None) -> None:
    with pytest.raises(DashScopeError) as exc:
        DashScopeAudioTranscriptionConfig.file_parameters({"diarization_enabled": enabled, "speaker_count": count})
    assert exc.value.status_code == 400


def test_filetrans_false_is_not_truthy() -> None:
    assert DashScopeAudioTranscriptionConfig.file_parameters({"diarization_enabled": "false"}) == {
        "diarization_enabled": False
    }
