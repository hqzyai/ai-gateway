from __future__ import annotations

from pathlib import Path

import httpx
from pydantic import BaseModel, Field, ValidationError

from litellm._uuid import uuid
from litellm.litellm_core_utils.audio_utils.utils import process_audio_file
from litellm.types.utils import FileTypes

from ..common_utils import DashScopeError


class _UploadPolicy(BaseModel):
    upload_host: str = Field(min_length=1)
    upload_dir: str = Field(min_length=1)
    oss_access_key_id: str = Field(min_length=1)
    signature: str = Field(min_length=1)
    policy: str = Field(min_length=1)
    x_oss_object_acl: str = Field(min_length=1)
    x_oss_forbid_overwrite: str = Field(min_length=1)


class _PolicyResponse(BaseModel):
    data: _UploadPolicy


def policy_request(base: str, model: str, authorization: str, timeout: float | httpx.Timeout) -> httpx.Request:
    return httpx.Request(
        "GET",
        f"{base}/uploads",
        params=httpx.QueryParams(action="getPolicy", model=model),
        headers=(("Authorization", authorization),),
        extensions={"timeout": httpx.Timeout(timeout).as_dict()},
    )


def upload_request(
    response: httpx.Response, audio_file: FileTypes, timeout: float | httpx.Timeout
) -> tuple[httpx.Request, str]:
    if not response.is_success:
        raise DashScopeError(
            response.status_code if response.is_error else 502, "DashScope upload policy request failed."
        )
    try:
        policy = _PolicyResponse.model_validate_json(response.content).data
        host = httpx.URL(policy.upload_host)
    except (ValidationError, httpx.InvalidURL):
        raise DashScopeError(502, "Invalid DashScope upload policy.") from None
    if host.scheme != "https" or not host.host.endswith(".aliyuncs.com") or host.userinfo or host.port:
        raise DashScopeError(502, "Invalid DashScope OSS upload host.")
    audio = process_audio_file(audio_file)
    if not audio.file_content:
        raise DashScopeError(400, "DashScope filetrans requires a non-empty audio file.")
    extension = Path(audio.filename).suffix.lower() or ".wav"
    if not extension[1:].isalnum() or len(extension) > 12:
        raise DashScopeError(400, "Invalid audio file extension.")
    filename = f"{uuid.uuid4().hex}{extension}"
    key = f"{policy.upload_dir.rstrip('/')}/{filename}"
    request = httpx.Request(
        "POST",
        host,
        files=(
            ("OSSAccessKeyId", (None, policy.oss_access_key_id)),
            ("Signature", (None, policy.signature)),
            ("policy", (None, policy.policy)),
            ("x-oss-object-acl", (None, policy.x_oss_object_acl)),
            ("x-oss-forbid-overwrite", (None, policy.x_oss_forbid_overwrite)),
            ("key", (None, key)),
            ("success_action_status", (None, "200")),
            ("file", (filename, audio.file_content, audio.content_type)),
        ),
        extensions={"timeout": httpx.Timeout(timeout).as_dict()},
    )
    return request, f"oss://{key}"


def uploaded_url(response: httpx.Response, url: str) -> str:
    if response.status_code != 200:
        raise DashScopeError(502, f"DashScope temporary audio upload failed (HTTP {response.status_code}).")
    return url
