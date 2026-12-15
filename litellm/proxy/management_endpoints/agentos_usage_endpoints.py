"""Private BFF usage query: predicates, totals and a page share one SQL snapshot."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import math
from collections import UserDict
from collections.abc import Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from operator import attrgetter
from typing import Literal, Protocol, runtime_checkable

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from prisma.errors import RawQueryError
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator

TEXT_FIELDS = (
    "model",
    "model_group",
    "model_id",
    "actual_model",
    "provider",
    "key_alias",
    "end_user",
    "request_id",
    "session_id",
    "error_code",
    "error_message",
    "status_filter",
    "call_type",
)
RANGES = ("spend", "tokens", "duration_ms")
EXTRA_METRICS = (
    "cache_creation_input_tokens",
    "compression_saved_tokens",
    "compression_savings_spend",
    "prompt_caching_savings_spend",
    "compression_gross_saved_tokens",
    "compression_extra_input_tokens",
    "compression_requests",
    "compression_gross_savings_spend",
    "compression_extra_input_spend",
)


class UsageQuery(BaseModel):
    start: datetime
    end: datetime
    timezone: int = Field(default=0, ge=-840, le=840)
    filters: Mapping[str, str] = Field(default_factory=dict)
    user_ids: list[str] = Field(  # mutable-ok: Prisma binds this JSON list as a PostgreSQL text[] parameter.
        default_factory=list
    )
    include_unowned: bool = False
    deployment_models: Mapping[str, str] = Field(default_factory=dict)
    include_records: bool = False
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=10, ge=1, le=100)

    @model_validator(mode="after")
    def validate_query(self) -> UsageQuery:
        if not timedelta(0) < self.end - self.start <= timedelta(days=366):
            raise ValueError("Invalid usage date range")
        allowed = frozenset(
            (
                *TEXT_FIELDS,
                "search",
                "api_key",
                "actual_model_aliases",
                "usage_category",
                *(f"{b}_{n}" for n in RANGES for b in ("min", "max")),
            )
        )
        if frozenset(self.filters) - allowed or any(len(v) > 500 for v in self.filters.values()):
            raise ValueError("Invalid usage filters")
        if self.filters.get("usage_category", "llm") not in ("llm", "mcp"):
            raise ValueError("Invalid usage category")
        if self.filters.get("status_filter", "") not in ("", "success", "failure"):
            raise ValueError("Invalid usage status")
        if self.filters.get("actual_model_aliases"):
            aliases = TypeAdapter[JsonValue](JsonValue).validate_json(self.filters["actual_model_aliases"])
            if (
                not isinstance(aliases, list)
                or not 1 <= len(aliases) <= 8
                or any(not isinstance(value, str) or not value.strip() or len(value) > 200 for value in aliases)
                or len(frozenset(str(value) for value in aliases)) != len(aliases)
            ):
                raise ValueError("Invalid actual model aliases")
        for name in RANGES:
            lo, hi = self.filters.get(f"min_{name}"), self.filters.get(f"max_{name}")
            if any(v and (not math.isfinite(float(v)) or float(v) < 0) for v in (lo, hi)):
                raise ValueError("Invalid usage range")
            if lo and hi and float(lo) > float(hi):
                raise ValueError("Invalid usage range")
        return self


def _object(expr: str) -> str:
    # JSON columns and legacy JSON-encoded strings both occur in retained logs.
    return (
        f"CASE WHEN jsonb_typeof({expr}) = 'object' THEN {expr} "
        f"WHEN jsonb_typeof({expr}) = 'string' AND pg_input_is_valid({expr} #>> '{{}}', 'jsonb') "
        f"THEN CASE WHEN jsonb_typeof(({expr} #>> '{{}}')::jsonb) = 'object' "
        f"THEN ({expr} #>> '{{}}')::jsonb ELSE '{{}}'::jsonb END ELSE '{{}}'::jsonb END"
    )


def _number(expr: str) -> str:
    return (
        f"CASE WHEN pg_input_is_valid(({expr})::text, 'double precision') "
        f"AND lower(({expr})::text) NOT IN ('nan', 'infinity', '-infinity', 'inf', '-inf') "
        f"THEN ({expr})::double precision ELSE 0 END"
    )


def _optional_number(expr: str) -> str:
    return _number(expr).removesuffix(" ELSE 0 END") + " END"


def _price_expression(name: str) -> str:
    tiers = tuple(
        f"CASE WHEN prompt_tokens > {limit * 1000} THEN saved_prices->>'{name}_above_{limit}k_tokens' END"
        for limit in (512, 272, 200, 128)
    )
    candidates = (*tiers, f"saved_prices->>'{name}'")
    return (
        "COALESCE("
        + ", ".join(f"CASE WHEN ({value}) >= 0 THEN ({value}) END" for value in map(_optional_number, candidates))
        + ")"
    )


def _savings_expression(name: str, calculated: str) -> str:
    recorded = _optional_number(f"recorded_savings->>'{name}'")
    legacy = _optional_number(f"COALESCE(extra->>'{name}', billing_{name} #>> '{{}}', usage->>'{name}')")
    return f"COALESCE(({recorded}), ({legacy}), ({calculated}))"


def build_query(query: UsageQuery) -> tuple[str, tuple[object, ...]]:
    """Only trusted identifiers enter SQL; all caller values are bound parameters."""
    values: tuple[object, ...] = ()

    def bind(value: object) -> str:
        nonlocal values
        values += (value,)
        return f"${len(values)}"

    scope = (
        f"\"startTime\" >= ({bind(query.start)}::timestamptz AT TIME ZONE 'UTC')",
        f"\"startTime\" < ({bind(query.end)}::timestamptz AT TIME ZONE 'UTC')",
    )
    if not query.include_unowned:
        scope += (f'"user" = ANY({bind(query.user_ids)}::text[])',)
    category = query.filters.get("usage_category")
    if category == "mcp":
        scope += ("call_type = 'call_mcp_tool'",)
    elif category == "llm":
        scope += ("COALESCE(call_type, '') NOT IN ('call_mcp_tool', 'list_mcp_tools')",)
    predicates: tuple[str, ...] = ()
    for key, value in query.filters.items():
        if not value or key == "usage_category":
            continue
        if key == "actual_model_aliases":
            predicates += (f"actual_model = ANY({bind(TypeAdapter(list[str]).validate_json(value))}::text[])",)
        elif key in ("search", "key_alias", "session_id", "error_message"):
            # strpos treats %, _ and backslash literally, unlike LIKE.
            column = (
                "concat_ws(' ', " + ", ".join((*TEXT_FIELDS, '"user"', "api_key")) + ")" if key == "search" else key
            )
            clause = f"strpos(lower({column}), lower({bind(value)})) > 0"
            if key == "session_id":
                scope += (clause,)
            else:
                predicates += (clause,)
        elif key in (*TEXT_FIELDS, "api_key"):
            clause = f"{key} = {bind(value)}"
            if key in ("api_key", "model", "model_group", "model_id", "request_id", "end_user", "call_type"):
                scope += (clause,)
            else:
                predicates += (clause,)
        else:
            bound, name = key.split("_", 1)
            column = (
                'COALESCE(request_duration_ms, EXTRACT(EPOCH FROM ("endTime" - "startTime")) * 1000)'
                if name == "duration_ms"
                else _number("total_tokens" if name == "tokens" else "spend")
            )
            scope += (f"{column} {'>=' if bound == 'min' else '<='} {bind(float(value))}",)

    metrics = tuple((name, _number(name)) for name in ("spend", "prompt_tokens", "completion_tokens", "total_tokens"))
    metrics += (
        ("api_requests", "1"),
        ("successful_requests", "(status_filter = 'success')::int"),
        (
            "failed_requests",
            "(status_filter = 'failure')::int" if category == "mcp" else "(status_filter <> 'success')::int",
        ),
    )
    if category == "mcp":
        metrics += (
            ("duration_sum_ms", "CASE WHEN duration_ms >= 0 THEN duration_ms ELSE 0 END"),
            ("duration_count", "CASE WHEN duration_ms >= 0 THEN 1 ELSE 0 END"),
        )
    metrics += (
        (
            "cache_read_input_tokens",
            _number(
                "COALESCE(extra->>'cache_read_input_tokens', billing_cache_read_input_tokens #>> '{}', "
                "usage->>'cache_read_input_tokens', token_details->>'cached_tokens')"
            ),
        ),
    )
    metrics += tuple(
        (name, _number(f"COALESCE(extra->>'{name}', billing_{name} #>> '{{}}', usage->>'{name}')"))
        for name in EXTRA_METRICS
    )
    raw_metric_columns = ", ".join(f"{expr} AS m_{name}" for name, expr in metrics)
    raw_metric_names = ", ".join(f"m_{name}" for name, _ in metrics)
    cache_tokens = "m_cache_read_input_tokens"
    compression_names = (
        ("compression_savings_spend", "compression_saved_tokens"),
        ("compression_gross_savings_spend", "compression_gross_saved_tokens"),
        ("compression_extra_input_spend", "compression_extra_input_tokens"),
    )
    compression_amounts = tuple(
        (name, f"COALESCE(known_{name}, CASE WHEN m_{tokens} = 0 THEN 0 ELSE m_{tokens} * input_price END)")
        for name, tokens in compression_names
    )
    amounts = (
        *compression_amounts,
        (
            "prompt_caching_savings_spend",
            "COALESCE(known_prompt_caching_savings_spend, "
            f"CASE WHEN ({cache_tokens}) = 0 THEN 0 "
            f"WHEN input_price IS NULL THEN NULL "
            f"WHEN actual_cache_cost >= 0 THEN GREATEST(0, ({cache_tokens}) * input_price - actual_cache_cost) "
            f"WHEN cache_price IS NOT NULL THEN ({cache_tokens}) * GREATEST(0, input_price - cache_price) END)",
        ),
    )
    amount_columns = ", ".join(f"({value}) AS saved_{name}" for name, value in amounts)
    known_amount_columns = ", ".join(f"{_savings_expression(name, 'NULL')} AS known_{name}" for name, _ in amounts)
    known_amount_names = ", ".join(f"known_{name}" for name, _ in amounts)
    compression_unknown = " OR ".join(f"saved_{name} IS NULL" for name, _ in compression_names)
    cache_unknown = "saved_prompt_caching_savings_spend IS NULL"
    amount_names = frozenset(name for name, _ in amounts)
    metrics = tuple(
        (name, f"COALESCE(saved_{name}, 0)" if name in amount_names else f"m_{name}") for name, _ in metrics
    )
    metrics += (
        ("compression_unpriced_requests", f"({compression_unknown})::int"),
        ("cache_unpriced_requests", f"({cache_unknown})::int"),
        ("savings_unpriced_requests", f"({compression_unknown} OR {cache_unknown})::int"),
    )
    metric_columns = ", ".join(f"{expr} AS m_{name}" for name, expr in metrics)
    metric_sums = ", ".join(f"'{name}', SUM(m_{name})" for name, _ in metrics)
    shift = bind(query.timezone)
    limit = bind(query.page_size if query.include_records else 0)
    offset = bind((query.page - 1) * query.page_size)
    identities = bind(json.dumps(query.deployment_models))
    historical_upstream = "billing_spend_logs_metadata #>> '{agentos_routing_hops,-1,upstream}'"
    mapped_upstream = f"({identities}::jsonb)->>model_id"
    # A saved hop wins if the deployment has since changed its upstream. When
    # the names still agree, the catalog mapping only supplies the vendor namespace.
    historical_identity = (
        f"CASE WHEN regexp_replace({historical_upstream}, '^openai/', '') = "
        f"regexp_replace({mapped_upstream}, '^[^/]+/', '') THEN {mapped_upstream} "
        f"ELSE {historical_upstream} END"
    )
    dimensions = "day, model, model_group, model_id, actual_model, provider, api_key, key_alias, user_id, key_hash"
    identity_columns = 'request_id, "startTime", model, model_group, model_id, actual_model, provider, api_key, key_alias, user_id, key_hash, status_filter'
    tool_column = "mcp_namespaced_tool_name," if category == "mcp" else ""
    fallback_status = "'unknown'" if category == "mcp" else "'success'"
    if category == "mcp":
        dimensions += ", mcp_namespaced_tool_name"
        identity_columns += ", mcp_namespaced_tool_name"
    # SpendLogs metadata can contain large request context. Extract its small
    # billing subset once, rather than repeatedly decompressing the TOAST value.
    metadata_keys = (
        "agentos_provider",
        "agentos_upstream_model",
        "model_info",
        "spend_logs_metadata",
        "agentos_key_alias",
        "user_api_key_alias",
        "status",
        "error_information",
        "additional_usage_values",
        "usage_object",
        "user_api_key_hash",
        "user_api_key_user_id",
        "user_api_key_team_id",
        "user_api_key_org_id",
        "cache_read_input_tokens",
        "model_map_information",
        "cost_breakdown",
        "optimization_savings",
        *EXTRA_METRICS,
    )
    metadata_columns = ", ".join(f"{key} jsonb" for key in metadata_keys)
    metadata_object = ", ".join(f"billing.{key} AS billing_{key}" for key in metadata_keys)
    sql = f"""
        WITH scoped AS NOT MATERIALIZED (
            SELECT logs.request_id, logs."startTime", logs."endTime", logs.model, logs.model_group, logs.model_id,
                   logs.api_key, logs."user", logs.team_id, logs.organization_id,
                   logs.session_id, logs.end_user, logs.call_type, logs.status,
                   logs.custom_llm_provider, logs.spend, logs.total_tokens, logs.prompt_tokens,
                   logs.completion_tokens, logs.request_duration_ms, {tool_column}
                   {metadata_object}
            FROM "LiteLLM_SpendLogs" AS logs
            CROSS JOIN LATERAL jsonb_to_record({_object("logs.metadata::jsonb")}) AS billing({metadata_columns})
            WHERE {" AND ".join(scope)}
        ), normalized AS NOT MATERIALIZED (
            SELECT *,
                COALESCE(NULLIF(billing_agentos_upstream_model #>> '{{}}', ''),
                         NULLIF(billing_model_info #>> '{{agentos_upstream_model}}', ''),
                         NULLIF(billing_spend_logs_metadata #>> '{{agentos_upstream_model}}', ''),
                         NULLIF({historical_identity}, ''),
                         NULLIF(({identities}::jsonb)->>model_id, ''),
                         '__unattributed__') AS actual_model,
                COALESCE(NULLIF(lower(btrim(billing_agentos_provider #>> '{{}}')), ''),
                         NULLIF(lower(btrim(billing_model_info #>> '{{litellm_provider}}')), ''),
                         CASE WHEN billing_model_info #>> '{{agentos_upstream_model}}' LIKE '%/%'
                              THEN lower(split_part(billing_model_info #>> '{{agentos_upstream_model}}', '/', 1)) END,
                         NULLIF(custom_llm_provider, ''), 'unknown') AS provider,
                COALESCE(NULLIF(billing_agentos_key_alias #>> '{{}}', ''), billing_user_api_key_alias #>> '{{}}', '') AS key_alias,
                CASE WHEN api_key IN (
                    '9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20',
                    '75c57961c79bdf4f909caac56e266816d2bdb76af5c68dcf78c71ac4c74d0db1'
                ) AND COALESCE(model, '') = '' AND COALESCE(call_type, '') = ''
                    AND COALESCE(spend, 0) = 0 AND COALESCE("user", '') IN ('', 'default_user_id')
                    AND COALESCE(team_id, '') = '' AND COALESCE(organization_id, '') = ''
                    AND COALESCE(billing_user_api_key_user_id #>> '{{}}', '') = ''
                    AND COALESCE(billing_user_api_key_team_id #>> '{{}}', '') = ''
                    AND COALESCE(billing_user_api_key_org_id #>> '{{}}', '') = ''
                THEN CASE WHEN billing_error_information #>> '{{error_code}}' = '401'
                    AND billing_error_information #>> '{{error_class}}' = 'KeyNotFoundError'
                    THEN 'success' ELSE 'failure' END
                ELSE COALESCE(NULLIF(status, ''), NULLIF(billing_status #>> '{{}}', ''), {fallback_status}) END AS status_filter,
                ({_object("billing_error_information")})->>'error_code' AS error_code,
                COALESCE(({_object("billing_error_information")})->>'error_message',
                         CASE WHEN jsonb_typeof(billing_error_information) = 'string'
                              THEN billing_error_information #>> '{{}}' END, '') AS error_message,
                COALESCE(request_duration_ms, EXTRACT(EPOCH FROM ("endTime" - "startTime")) * 1000) AS duration_ms,
                {_object("billing_additional_usage_values")} AS extra,
                {_object("billing_usage_object")} AS usage
            FROM scoped
        ), with_details AS NOT MATERIALIZED (
            SELECT *, COALESCE(NULLIF({_object("usage->'prompt_tokens_details'")}, '{{}}'::jsonb),
                               {_object("extra->'prompt_tokens_details'")}) AS token_details,
                {_object("billing_model_map_information #> '{model_map_value}'")} AS saved_prices,
                {_object("billing_optimization_savings")} AS recorded_savings
            FROM normalized WHERE {" AND ".join(predicates) or "TRUE"}
        ), with_metrics AS MATERIALIZED (
            SELECT request_id, "startTime", model, model_group, model_id, actual_model, provider, api_key, key_alias,
                "user" AS user_id, billing_user_api_key_hash #>> '{{}}' AS key_hash, status_filter, prompt_tokens,
                {tool_column} {raw_metric_columns}, {known_amount_columns}, saved_prices,
                {_optional_number("billing_cost_breakdown #>> '{cache_read_cost}'")} AS actual_cache_cost
            FROM with_details
        ), with_prices AS NOT MATERIALIZED (
            SELECT {identity_columns}, {raw_metric_names}, {known_amount_names}, actual_cache_cost,
                {_price_expression("input_cost_per_token")} AS input_price,
                {_price_expression("cache_read_input_token_cost")} AS cache_price
            FROM with_metrics
        ), with_amounts AS NOT MATERIALIZED (
            SELECT {identity_columns}, {raw_metric_names}, {amount_columns} FROM with_prices
        ), filtered AS MATERIALIZED (
            SELECT {identity_columns}, {metric_columns},
                   ("startTime" - ({shift}::int * interval '1 minute'))::date::text AS day
            FROM with_amounts
        ), buckets AS (
            SELECT {dimensions}, jsonb_build_object({metric_sums}) AS metrics
            FROM filtered GROUP BY {dimensions}
        ), records AS (
            SELECT request_id, ("startTime" AT TIME ZONE 'UTC') AS "startTime", model, model_group, model_id, actual_model, provider, key_alias,
                   user_id, status_filter AS status, m_spend AS spend, m_total_tokens AS total_tokens
            FROM filtered ORDER BY "startTime" DESC, request_id DESC LIMIT {limit} OFFSET {offset}
        )
        SELECT COALESCE((SELECT jsonb_agg(to_jsonb(buckets)) FROM buckets), '[]'::jsonb) AS buckets,
               COALESCE((SELECT jsonb_agg(to_jsonb(records) ORDER BY "startTime" DESC, request_id DESC)
                         FROM records), '[]'::jsonb) AS records,
               (SELECT COUNT(*) FROM filtered) AS records_total,
               1 AS savings_schema_version
    """
    return sql, values


async def require_master_key(request: Request) -> None:
    from litellm.proxy.proxy_server import master_key

    expected = f"Bearer {master_key}" if master_key else ""
    if not expected or not hmac.compare_digest(request.headers.get("authorization", ""), expected):
        raise HTTPException(403, "Usage query requires gateway master key")


router = APIRouter()


class DailyUsageQuery(BaseModel):
    start_date: date | None = None
    end_date: date | None = None
    timezone: int = Field(default=0, ge=-840, le=840)
    user_ids: list[str] = Field(  # mutable-ok: Native daily activity accepts a list of authorized user IDs.
        default_factory=list
    )
    include_unowned: bool = False
    model: str | None = None
    api_key: str | None = None

    @model_validator(mode="after")
    def validate_dates(self) -> DailyUsageQuery:
        if (
            self.start_date
            and self.end_date
            and not timedelta(0) <= self.end_date - self.start_date < timedelta(days=366)
        ):
            raise ValueError("Invalid usage date range")
        return self


@router.post("/agentos/usage/daily", dependencies=(Depends(require_master_key),))
async def query_daily_usage(query: DailyUsageQuery) -> object:
    """Use native daily metrics once for the complete BFF-authorized user scope."""
    from litellm.proxy.management_endpoints.common_daily_activity import (
        get_daily_activity_aggregated,  # pyright: ignore[reportUnknownVariableType]  # Existing native daily aggregation has partially annotated parameters.
    )
    from litellm.proxy.proxy_server import prisma_client

    return await get_daily_activity_aggregated(
        prisma_client=prisma_client,
        table_name="litellm_dailyuserspend",
        entity_id_field="user_id",
        entity_id=None if query.include_unowned else query.user_ids,
        entity_metadata_field=None,
        start_date=query.start_date.isoformat() if query.start_date else None,
        end_date=query.end_date.isoformat() if query.end_date else None,
        model=query.model,
        api_key=query.api_key,
        timezone_offset_minutes=query.timezone,
    )


class UsageTransaction(Protocol):
    async def execute_raw(self, query: str) -> object: ...
    async def query_raw(self, query: str, *values: object) -> object: ...


class UsageDatabase(Protocol):
    def tx(self, *, timeout: timedelta, max_wait: timedelta) -> AbstractAsyncContextManager[UsageTransaction]: ...


@runtime_checkable
class UsageTransactionFactory(Protocol):
    def __call__(self, *, timeout: timedelta, max_wait: timedelta) -> AbstractAsyncContextManager[UsageTransaction]: ...


@dataclass(frozen=True)
class UsageDatabaseAdapter:
    tx: UsageTransactionFactory


async def _execute_usage_query(query: UsageQuery, db: UsageDatabase, slots: asyncio.Semaphore) -> Mapping[str, object]:
    try:
        await asyncio.wait_for(slots.acquire(), timeout=0.25)
    except TimeoutError as exc:
        raise HTTPException(503, "usage_query_busy") from exc
    sql, values = build_query(query)
    try:
        async with db.tx(timeout=timedelta(seconds=25), max_wait=timedelta(seconds=1)) as tx:
            await tx.execute_raw("SET TRANSACTION READ ONLY")
            await tx.execute_raw("SET LOCAL statement_timeout = '20s'")
            await tx.execute_raw("SET LOCAL jit = off")
            await tx.execute_raw("SET LOCAL work_mem = '64MB'")
            rows = TypeAdapter(tuple[Mapping[str, object], ...]).validate_python(await tx.query_raw(sql, *values))
    except RawQueryError as exc:
        if "statement timeout" in str(exc):
            raise HTTPException(504, "usage_query_timeout") from exc
        raise
    finally:
        slots.release()
    result = dict(  # mutable-ok: Decode legacy JSON-string fields in the native response dictionary.
        rows[0]
    )
    for key in ("buckets", "records"):
        value = result[key]
        if isinstance(value, str):
            result[key] = TypeAdapter[JsonValue](JsonValue).validate_json(value)
    return result


@dataclass(frozen=True)
class UsageQueryRunner:
    slots: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(2))
    pending: UserDict[str, asyncio.Task[Mapping[str, object]]] = field(default_factory=UserDict)

    async def run(self, query: UsageQuery, db: UsageDatabase) -> Mapping[str, object]:
        key = hashlib.sha256(json.dumps(query.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()
        cached = self.pending.get(key)
        if cached is not None:
            return await asyncio.shield(cached)
        if len(self.pending) >= 32:
            raise HTTPException(503, "usage_query_busy")
        task = asyncio.create_task(_execute_usage_query(query, db, self.slots))
        self.pending.update(((key, task),))

        def finished(completed: asyncio.Task[Mapping[str, object]]) -> None:
            self.pending.pop(key, None)
            if not completed.cancelled():
                completed.exception()

        task.add_done_callback(finished)
        return await asyncio.shield(task)


@router.post("/agentos/usage/query", dependencies=(Depends(require_master_key),))
async def query_usage(query: UsageQuery, request: Request) -> Mapping[str, object]:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(503, "Usage storage unavailable")
    app = request.scope.get("app")
    assert isinstance(app, FastAPI)
    runner = getattr(app.state, "agentos_usage_runner", None)
    if not isinstance(runner, UsageQueryRunner):
        runner = UsageQueryRunner()
        app.state.agentos_usage_runner = runner
    transaction_factory = TypeAdapter(
        UsageTransactionFactory, config=ConfigDict(arbitrary_types_allowed=True)
    ).validate_python(getattr(prisma_client.db, "tx"))
    return await runner.run(query, UsageDatabaseAdapter(transaction_factory))


class PricingImport(BaseModel):
    data: Mapping[str, Mapping[str, JsonValue]] = Field(min_length=1, max_length=10000)


@router.put("/model/cost_map/overrides/import", dependencies=(Depends(require_master_key),))
async def import_pricing_rules(body: PricingImport) -> Mapping[str, object]:
    from litellm.proxy.management_endpoints import model_cost_map_endpoints as native

    try:
        imported = await native.apply_pricing_import(body.data)
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, "Invalid pricing snapshot") from exc
    return {  # mutable-ok: FastAPI serializes this native JSON endpoint response.
        "status": "success",
        "imported": imported,
    }


class EmployeeBudgetQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    publication_type: Literal["agent_api", "chat_share"] | None = None
    user_ids: tuple[str, ...] = Field(min_length=1)
    instance_ids: tuple[str, ...] = ()
    start_date: date
    end_date: date
    reset_at: datetime

    @model_validator(mode="after")
    def validate_window(self) -> EmployeeBudgetQuery:
        if not timedelta(0) < self.end_date - self.start_date <= timedelta(days=32):
            raise ValueError("Invalid employee budget window")
        return self


def employee_budget_query(query: EmployeeBudgetQuery) -> tuple[str, tuple[object, ...]]:
    metadata = _object("metadata::jsonb")
    sql = f"""
    WITH owned_keys AS (
      SELECT token FROM "LiteLLM_VerificationToken"
      WHERE ($6::text IS NULL AND user_id IN (SELECT jsonb_array_elements_text($1::jsonb)))
         OR ({metadata}->>'key_type' = ANY(CASE WHEN $6::text IS NULL THEN ARRAY['agent_api', 'chat_share'] ELSE ARRAY[$6::text] END)
             AND {metadata}->>'agent_instance_id' IN (SELECT jsonb_array_elements_text($2::jsonb)))
      UNION
      SELECT token FROM "LiteLLM_DeletedVerificationToken"
      WHERE ($6::text IS NULL AND user_id IN (SELECT jsonb_array_elements_text($1::jsonb)))
         OR ({metadata}->>'key_type' = ANY(CASE WHEN $6::text IS NULL THEN ARRAY['agent_api', 'chat_share'] ELSE ARRAY[$6::text] END)
             AND {metadata}->>'agent_instance_id' IN (SELECT jsonb_array_elements_text($2::jsonb)))
    ), historical AS (
      SELECT COALESCE(SUM(spend), 0) AS spend,
             COALESCE(SUM(api_requests), 0) AS requests,
             COALESCE(SUM(prompt_tokens + completion_tokens), 0) AS tokens
      FROM "LiteLLM_DailyUserSpend"
      WHERE date >= $3 AND date < $4
        AND (($6::text IS NULL AND user_id IN (SELECT jsonb_array_elements_text($1::jsonb))) OR api_key IN (SELECT token FROM owned_keys))
    ), current_counter AS (
      SELECT COALESCE(MAX(spend), 0) AS spend FROM "LiteLLM_UserTable"
      WHERE $6::text IS NULL AND user_id IN (SELECT jsonb_array_elements_text($1::jsonb)) AND budget_duration = '1mo'
        AND budget_reset_at = ($5::timestamptz AT TIME ZONE 'UTC')
    )
    SELECT GREATEST(historical.spend, current_counter.spend) AS total_spend,
           historical.requests AS total_api_requests, historical.tokens AS total_tokens
    FROM historical CROSS JOIN current_counter
    """
    return sql, (
        json.dumps(query.user_ids),
        json.dumps(query.instance_ids),
        query.start_date.isoformat(),
        query.end_date.isoformat(),
        query.reset_at,
        query.publication_type,
    )


@runtime_checkable
class EmployeeBudgetQueryExecutor(Protocol):
    async def __call__(self, query: str, *values: object) -> object: ...


@router.post("/agentos/usage/employee-budget", dependencies=(Depends(require_master_key),))
async def query_employee_budget(query: EmployeeBudgetQuery) -> Mapping[str, JsonValue]:
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(503, "Usage storage unavailable")
    sql, values = employee_budget_query(query)
    execute = TypeAdapter(EmployeeBudgetQueryExecutor, config=ConfigDict(arbitrary_types_allowed=True)).validate_python(
        attrgetter("query_raw")(prisma_client.db)
    )
    rows = TypeAdapter[tuple[dict[str, JsonValue], ...]](tuple[dict[str, JsonValue], ...]).validate_python(
        await execute(sql, *values)
    )
    return rows[0]
