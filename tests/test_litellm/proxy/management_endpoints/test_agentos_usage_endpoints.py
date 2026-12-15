import json
import asyncio
import os
import re
import sys
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from litellm.proxy.management_endpoints import agentos_usage_endpoints as gateway


def test_usage_sql_keeps_filters_bound_and_savings_versioned():
    variants = (
        ({},)
        + tuple({key: ("success" if key == "status_filter" else "中文 %_\\ injection")} for key in gateway.TEXT_FIELDS)
        + tuple({f"{bound}_{name}": "1.25"} for name in gateway.RANGES for bound in ("min", "max"))
        + (
            {"actual_model_aliases": '["dashscope/model", "model"]'},
            {
                "search": "x",
                "session_id": "y",
                "api_key": "hash",
                "min_tokens": "1",
                "max_tokens": "200",
                "provider": "dashscope",
            },
        )
    )
    for filters in variants:
        for unowned in (False, True):
            for records in (False, True):
                request = gateway.UsageQuery(
                    start="2026-10-01T00:00:00Z",
                    end="2026-10-20T00:00:00Z",
                    filters=filters,
                    user_ids=["u1", "u2"],
                    include_unowned=unowned,
                    include_records=records,
                    page=3,
                    page_size=9,
                    timezone=-480,
                    deployment_models={"deployment": "dashscope/model"},
                )
                sql, parameters = gateway.build_query(request)
                assert "1 AS savings_schema_version" in sql
                assert "中文" not in sql
                assert "optimization_savings" in sql
                assert len(parameters) == max(int(value) for value in re.findall(r"\$(\d+)", sql))


def query(**kwargs):
    return gateway.UsageQuery(start="2026-09-22T00:00:00Z", end="2026-09-29T00:00:00Z", **kwargs)


@pytest.fixture
def db():
    import psycopg

    dsn = os.environ.get("AGENTOS_USAGE_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set AGENTOS_USAGE_TEST_DATABASE_URL to run PostgreSQL usage regressions")
    with psycopg.connect(dsn) as conn:
        # TEMP shadows the real table and the transaction always rolls back.
        conn.execute("""CREATE TEMP TABLE "LiteLLM_SpendLogs" (
            request_id text PRIMARY KEY, "startTime" timestamp, "endTime" timestamp,
            model text, model_group text, model_id text, api_key text, "user" text,
            session_id text, end_user text, call_type text, status text, custom_llm_provider text,
            spend double precision, total_tokens bigint, prompt_tokens bigint, completion_tokens bigint,
            request_duration_ms double precision, metadata jsonb
        )""")
        conn.execute(
            """INSERT INTO "LiteLLM_SpendLogs"
            SELECT 'request-' || n, '2026-09-22 16:00:00'::timestamp, '2026-09-22 16:00:01'::timestamp,
                   'model-a', 'group-a', 'deployment-a', 'hash-a', 'alice', 'SESSION-%%_abc',
                   'customer-a', 'acompletion', 'failure', 'openai', 0.25, 30, 20, 10, NULL,
                   %s::jsonb
            FROM generate_series(1, 10005) AS n""",
            (
                json.dumps(
                    {
                        "agentos_key_alias": "Key 中文 %_Alpha",
                        "user_api_key_alias": "old-alias",
                        "agentos_provider": "siliconflow",
                        "error_information": {"error_code": "429", "error_message": "Rate limit exceeded"},
                        "additional_usage_values": {"compression_saved_tokens": -3, "compression_savings_spend": -0.1},
                        "usage_object": {"prompt_tokens_details": {"cached_tokens": 7}},
                    }
                ),
            ),
        )
        conn.execute('ALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN team_id text, ADD COLUMN organization_id text')
        try:
            yield conn
        finally:
            conn.rollback()


def run_query(db, **kwargs):
    sql, values = gateway.build_query(query(**kwargs))
    # Prisma uses $n; psycopg uses positional %s. Preserve repeated references.
    bound = [values[int(match[1]) - 1] for match in re.finditer(r"\$(\d+)", sql)]
    sql = re.sub(r"\$\d+", "%s", sql).replace("LIKE '%/%'", "LIKE '%%/%%'")
    row = db.execute(sql, bound).fetchone()
    return dict(zip(("buckets", "records", "records_total", "savings_schema_version"), row, strict=True))


@pytest.mark.parametrize("key", (
    "9df37f5e7cbc3c391d872742b5f286c242e733a09add9eeaa4d26a599bd90b20",
    "75c57961c79bdf4f909caac56e266816d2bdb76af5c68dcf78c71ac4c74d0db1",
))
@pytest.mark.parametrize("mismatch", (None, "key", "code", "class", "model", "call_type", "spend", "user", "team_id", "organization_id", "metadata_owner"))
def test_system_check_status_matches_logs_before_filtering_and_aggregation(db, key, mismatch):
    db.execute('DELETE FROM "LiteLLM_SpendLogs" WHERE request_id <> %s', ('request-1',))
    error = {"error_code": "500" if mismatch == "code" else "401", "error_class": "Exception" if mismatch == "class" else "KeyNotFoundError"}
    metadata = {"error_information": error}
    if mismatch == "metadata_owner":
        metadata["user_api_key_user_id"] = "alice"
    db.execute('''UPDATE "LiteLLM_SpendLogs" SET api_key=%s, model=%s, call_type=%s, spend=%s,
        "user"=%s, team_id=%s, organization_id=%s, metadata=%s::jsonb''', (
        "other-key" if mismatch == "key" else key,
        "model-a" if mismatch == "model" else "",
        "acompletion" if mismatch == "call_type" else "",
        0.25 if mismatch == "spend" else 0,
        "alice" if mismatch == "user" else "default_user_id",
        "team" if mismatch == "team_id" else None,
        "org" if mismatch == "organization_id" else None,
        json.dumps(metadata),
    ))
    result = run_query(db, include_unowned=True)
    metrics = result["buckets"][0]["metrics"]
    assert metrics["api_requests"] == 1
    assert metrics["successful_requests"] == (1 if mismatch is None else 0)
    assert metrics["failed_requests"] == (0 if mismatch is None else 1)
    assert metrics["total_tokens"] == 30
    assert metrics["spend"] == (0.25 if mismatch == "spend" else 0)
    for status in ("success", "failure"):
        filtered = run_query(db, include_unowned=True, filters={"status_filter": status}, include_records=True)
        assert filtered["records_total"] == int(status == ("success" if mismatch is None else "failure"))


@pytest.mark.parametrize(
    "prices, expected, unknown",
    [
        ({"input_cost_per_token": 0.01, "cache_read_input_token_cost": 0.002}, 0.056, 0),
        ({}, 0, 1),
    ],
)
def test_saved_price_recovery_and_missing_coverage(db, prices, expected, unknown):
    db.execute(
        'UPDATE "LiteLLM_SpendLogs" SET metadata = %s::jsonb',
        (
            json.dumps(
                {
                    "usage_object": {"prompt_tokens_details": {"cached_tokens": 7}},
                    "model_map_information": {"model_map_value": prices},
                }
            ),
        ),
    )
    result = run_query(db, include_unowned=True, filters={"request_id": "request-1"})
    assert result["savings_schema_version"] == 1
    metrics = result["buckets"][0]["metrics"]
    assert metrics["prompt_caching_savings_spend"] == pytest.approx(expected)
    assert metrics["cache_unpriced_requests"] == unknown
    assert metrics["compression_unpriced_requests"] == 0


@pytest.mark.parametrize(
    ("key", "matching", "excluded"),
    [
        ("search", "中文", "no-match"),
        ("search", "%_", "%X"),
        ("model_group", "group-a", "other-group"),
        ("session_id", "sion-%_a", "session-X"),
        ("key_alias", "%_alpha", "old-alias"),
        ("provider", "siliconflow", "openai"),
        ("model", "model-a", "model-b"),
        ("model_id", "deployment-a", "deployment-b"),
        ("api_key", "hash-a", "hash-b"),
        ("end_user", "customer-a", "customer-b"),
        ("request_id", "request-1", "request-nope"),
        ("call_type", "acompletion", "embedding"),
        ("status_filter", "failure", "success"),
        ("error_code", "429", "500"),
        ("error_message", "RATE LIMIT", "timeout"),
        ("min_spend", "0.25", "0.26"),
        ("max_spend", "0.25", "0"),
        ("min_tokens", "30", "31"),
        ("max_tokens", "30", "0"),
        ("min_duration_ms", "1000", "1001"),
        ("max_duration_ms", "1000", "0"),
    ],
)
def test_predicates_filter_before_count_and_pagination(db, key, matching, excluded):
    result = run_query(db, filters={key: matching}, user_ids=["alice"], include_records=True, page=2, page_size=2)
    assert result["records_total"] == (1 if key == "request_id" else 10005)
    assert len(result["records"]) == (0 if key == "request_id" else 2)
    assert run_query(db, filters={key: excluded}, include_unowned=True)["records_total"] == 0


def test_combined_filters_scope_totals_timezone_and_live_inserts(db):
    filters = {"search": "中文", "model_group": "group-a", "session_id": "abc", "key_alias": "alpha"}
    result = run_query(db, filters=filters, user_ids=["alice"], timezone=-480, include_records=True)
    assert result["records_total"] == 10005
    bucket = result["buckets"][0]
    assert bucket["day"] == "2026-09-23"
    assert bucket["metrics"]["spend"] == pytest.approx(2501.25)
    assert bucket["metrics"]["compression_saved_tokens"] == -30015
    assert bucket["metrics"]["compression_savings_spend"] == pytest.approx(-1000.5)
    assert bucket["metrics"]["cache_read_input_tokens"] == 70035
    assert bucket["metrics"]["failed_requests"] == 10005
    assert all(
        set(row)
        == {
            "request_id",
            "startTime",
            "model",
            "model_group",
            "model_id",
            "actual_model",
            "provider",
            "key_alias",
            "user_id",
            "status",
            "spend",
            "total_tokens",
        }
        for row in result["records"]
    )
    assert run_query(db, filters=filters, user_ids=["bob"])["records_total"] == 0
    assert run_query(db, filters=filters)["records_total"] == 0
    db.execute("DELETE FROM \"LiteLLM_SpendLogs\" WHERE request_id = 'request-1'")
    later = run_query(db, filters=filters, include_unowned=True, page=2, include_records=True)
    assert later["records_total"] == 10004
    assert later["buckets"][0]["metrics"]["api_requests"] == 10004


def test_literal_injection_is_a_bound_value(db):
    assert run_query(db, filters={"search": "' OR 1=1 --"}, include_unowned=True)["records_total"] == 0


@pytest.mark.parametrize("metadata", [None, [], "[]", "null", "invalid json", '{"agentos_key_alias":"legacy"}'])
def test_legacy_or_nonobject_metadata_does_not_break_usage(db, metadata):
    db.execute(
        "UPDATE \"LiteLLM_SpendLogs\" SET metadata = %s::jsonb WHERE request_id = 'request-1'", (json.dumps(metadata),)
    )
    result = run_query(db, filters={"request_id": "request-1"}, include_unowned=True, include_records=True)
    assert result["records_total"] == 1
    assert result["records"][0]["key_alias"] == ("legacy" if metadata == '{"agentos_key_alias":"legacy"}' else "")


@pytest.mark.parametrize(
    "filters",
    [
        {"unknown": "1"},
        {"min_tokens": "nan"},
        {"max_spend": "-1"},
        {"min_spend": "2", "max_spend": "1"},
        {"status_filter": "wrong"},
        {"usage_category": "other"},
    ],
)
def test_invalid_filters_are_rejected(filters):
    with pytest.raises(ValueError):
        query(filters=filters)


def test_query_parameters_never_become_sql():
    sql, values = gateway.build_query(query(filters={"search": "private needle"}, user_ids=["alice"]))
    assert "private needle" not in sql
    assert "private needle" in values
    assert "alice" not in sql
    assert "MATERIALIZED" in sql


@pytest.fixture
def usage_database():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    execute = AsyncMock(return_value=[{"buckets": [], "records": [], "records_total": 0}])
    transaction = SimpleNamespace(query_raw=execute, execute_raw=AsyncMock())
    context = AsyncMock()
    context.__aenter__.return_value = transaction
    return SimpleNamespace(tx=Mock(return_value=context)), transaction


@pytest.mark.asyncio
async def test_usage_resource_budget_is_local_and_finishes_before_bff_deadline(usage_database):
    from datetime import timedelta

    db, transaction = usage_database
    await gateway.UsageQueryRunner().run(query(), db)
    db.tx.assert_called_once_with(timeout=timedelta(seconds=25), max_wait=timedelta(seconds=1))
    settings = [call.args[0] for call in transaction.execute_raw.await_args_list]
    assert settings == [
        "SET TRANSACTION READ ONLY",
        "SET LOCAL statement_timeout = '20s'",
        "SET LOCAL jit = off",
        "SET LOCAL work_mem = '64MB'",
    ]
    transaction.query_raw.assert_awaited_once()


@pytest.mark.asyncio
async def test_usage_singleflight_survives_one_waiter_cancellation(usage_database):
    db, transaction = usage_database
    started, release = asyncio.Event(), asyncio.Event()

    async def execute(*args):
        started.set()
        await release.wait()
        return [{"buckets": [], "records": [], "records_total": 0}]

    transaction.query_raw.side_effect = execute
    runner = gateway.UsageQueryRunner()
    first = asyncio.create_task(runner.run(query(user_ids=["alice"]), db))
    await started.wait()
    second = asyncio.create_task(runner.run(query(user_ids=["alice"]), db))
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert (await second)["records_total"] == 0
    transaction.query_raw.assert_awaited_once()


@pytest.mark.asyncio
async def test_usage_capacity_rejects_other_scope_without_starting_another_query(usage_database):
    db, transaction = usage_database
    started, release = asyncio.Event(), asyncio.Event()

    async def execute(*args):
        started.set()
        await release.wait()
        return [{"buckets": [], "records": [], "records_total": 0}]

    transaction.query_raw.side_effect = execute
    runner = gateway.UsageQueryRunner(slots=asyncio.Semaphore(1))
    first = asyncio.create_task(runner.run(query(user_ids=["alice"]), db))
    await started.wait()
    try:
        with pytest.raises(gateway.HTTPException) as error:
            await runner.run(query(user_ids=["bob"]), db)
        assert error.value.status_code == 503
        assert error.value.detail == "usage_query_busy"
        transaction.query_raw.assert_awaited_once()
    finally:
        release.set()
        await first
    assert (await runner.run(query(user_ids=["bob"]), db))["records_total"] == 0
    assert transaction.query_raw.await_count == 2


@pytest.mark.asyncio
async def test_database_timeout_releases_capacity_and_is_not_cached(usage_database):
    from prisma.errors import RawQueryError

    db, transaction = usage_database
    transaction.query_raw.side_effect = RawQueryError({"user_facing_error": {"meta": {"message": "canceling statement due to statement timeout"}}})
    runner = gateway.UsageQueryRunner(slots=asyncio.Semaphore(1))
    with pytest.raises(gateway.HTTPException) as error:
        await runner.run(query(), db)
    assert error.value.status_code == 504
    transaction.query_raw.side_effect = None
    assert (await runner.run(query(), db))["records_total"] == 0
    assert transaction.query_raw.await_count == 2


@pytest.mark.asyncio
async def test_real_database_deadline_stops_query_and_rolls_back(monkeypatch):
    from prisma import Prisma

    dsn = os.environ.get("AGENTOS_USAGE_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Set AGENTOS_USAGE_TEST_DATABASE_URL to verify the real database deadline")
    db = Prisma(datasource={"url": dsn})
    await db.connect()
    runner = gateway.UsageQueryRunner(slots=asyncio.Semaphore(1))
    monkeypatch.setattr(gateway, "build_query", lambda _: ("SELECT pg_sleep(30)", ()))
    started = asyncio.get_running_loop().time()
    try:
        with pytest.raises(gateway.HTTPException) as error:
            await runner.run(query(), db)
        assert error.value.status_code == 504
        assert asyncio.get_running_loop().time() - started < 26
        rows = await db.query_raw("SELECT count(*)::int AS active FROM pg_stat_activity WHERE state='active' AND query='SELECT pg_sleep(30)'")
        assert rows[0]["active"] == 0
        assert not runner.slots.locked()
    finally:
        await db.disconnect()


@pytest.mark.asyncio
async def test_internal_route_requires_master_key_and_uses_one_statement(monkeypatch):
    from types import ModuleType, SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    proxy = ModuleType("litellm.proxy.proxy_server")
    proxy.__dict__["master_key"] = "test-master"
    execute = AsyncMock(return_value=[{"buckets": "[]", "records": "[]", "records_total": 0}])
    transaction = SimpleNamespace(query_raw=execute, execute_raw=AsyncMock())
    context = AsyncMock()
    context.__aenter__.return_value = transaction
    db = SimpleNamespace(tx=Mock(return_value=context))
    proxy.__dict__["prisma_client"] = SimpleNamespace(db=db)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy)
    app = FastAPI()
    app.include_router(gateway.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://gateway") as client:
        for auth in (None, "Bearer virtual-key"):
            response = await client.post(
                "/agentos/usage/query",
                json=query().model_dump(mode="json"),
                headers={"Authorization": auth} if auth else {},
            )
            assert response.status_code == 403
        execute.assert_not_called()
        response = await client.post(
            "/agentos/usage/query",
            json=query().model_dump(mode="json"),
            headers={"Authorization": "Bearer test-master"},
        )
        assert response.status_code == 200
        assert response.json() == {"buckets": [], "records": [], "records_total": 0}
        execute.assert_awaited_once()
        assert transaction.execute_raw.await_args_list[1].args == ("SET LOCAL statement_timeout = '20s'",)
        assert transaction.execute_raw.await_args_list[0].args == ("SET TRANSACTION READ ONLY",)


@pytest.mark.asyncio
@pytest.mark.parametrize("include_unowned", [False, True])
@pytest.mark.parametrize("dates", [{}, {"start_date": "2026-09-22", "end_date": "2026-09-28"}])
async def test_daily_usage_is_one_native_call_with_authorized_user_scope(monkeypatch, include_unowned, dates):
    from types import ModuleType
    from unittest.mock import AsyncMock

    proxy = ModuleType("litellm.proxy.proxy_server")
    proxy.__dict__.update(master_key="test-master", prisma_client=object())
    common = ModuleType("litellm.proxy.management_endpoints.common_daily_activity")
    fetch = AsyncMock(return_value={"results": [], "metadata": {}})
    common.__dict__["get_daily_activity_aggregated"] = fetch
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy)
    monkeypatch.setitem(sys.modules, "litellm.proxy.management_endpoints.common_daily_activity", common)
    app = FastAPI()
    app.include_router(gateway.router)
    body = {
        **dates,
        "timezone": -480,
        "user_ids": ["alice", "bob"],
        "include_unowned": include_unowned,
        "model": "model-a",
        "api_key": "hash-a",
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://gateway") as client:
        forbidden = await client.post("/agentos/usage/daily", json=body)
        assert forbidden.status_code == 403
        fetch.assert_not_called()
        response = await client.post("/agentos/usage/daily", json=body, headers={"Authorization": "Bearer test-master"})
    assert response.status_code == 200
    fetch.assert_awaited_once()
    assert fetch.await_args is not None
    params = fetch.await_args.kwargs
    assert params["entity_id"] == (None if include_unowned else ["alice", "bob"])
    assert params["start_date"] == dates.get("start_date") and params["end_date"] == dates.get("end_date")
    assert "include_entity_breakdown" not in params
    assert params["model"] == "model-a" and params["api_key"] == "hash-a"
    assert params["timezone_offset_minutes"] == -480


@pytest.mark.parametrize("start,end", [("2026-09-29", "2026-09-22"), ("2025-09-22", "2026-09-23")])
def test_daily_usage_rejects_invalid_date_ranges(start, end):
    with pytest.raises(ValueError):
        gateway.DailyUsageQuery(start_date=start, end_date=end)


def test_actual_model_filter_is_bound_and_distinct_from_requested_model():
    sql, values = gateway.build_query(
        query(
            filters={"actual_model": "dashscope/qwen3.8-flash"},
            deployment_models={"deployment-a": "dashscope/qwen3.8-flash"},
        )
    )
    assert "actual_model = $" in sql
    assert "actual_model" in sql.split("GROUP BY")[-1]
    assert "dashscope/qwen3.8-flash" not in sql
    assert "dashscope/qwen3.8-flash" in values


def test_actual_model_metadata_and_retained_identity_do_not_use_group_name(db):
    db.execute("UPDATE \"LiteLLM_SpendLogs\" SET status='success'")
    result = run_query(
        db,
        include_unowned=True,
        deployment_models={"deployment-a": "dashscope/qwen3.8-flash"},
        filters={"actual_model": "dashscope/qwen3.8-flash"},
    )
    assert result["records_total"] == 10005
    assert result["buckets"][0]["actual_model"] == "dashscope/qwen3.8-flash"
    assert run_query(db, include_unowned=True, filters={"actual_model": "model-a"})["records_total"] == 0
    db.execute(
        'UPDATE "LiteLLM_SpendLogs" SET metadata=jsonb_set(metadata,\'{model_info}\',\'{"agentos_upstream_model":"siliconflow/actual-model"}\')'
    )
    result = run_query(
        db,
        include_unowned=True,
        deployment_models={"deployment-a": "dashscope/qwen3.8-flash"},
        filters={"actual_model": "siliconflow/actual-model"},
    )
    assert result["records_total"] == 10005


def test_request_time_hop_wins_over_changed_deployment(db):
    db.execute(
        'UPDATE "LiteLLM_SpendLogs" SET metadata=%s::jsonb',
        (json.dumps({"spend_logs_metadata": {"agentos_routing_hops": [{"upstream": "dashscope/old-model"}]}}),),
    )
    result = run_query(
        db,
        include_unowned=True,
        deployment_models={"deployment-a": "dashscope/new-model"},
        filters={"actual_model": "dashscope/old-model"},
    )
    assert result["records_total"] == 10005


def test_actual_model_uses_final_hop_after_fallback(db):
    db.execute(
        'UPDATE "LiteLLM_SpendLogs" SET metadata=%s::jsonb',
        (
            json.dumps(
                {
                    "spend_logs_metadata": {
                        "agentos_routing_hops": [
                            {"upstream": "dashscope/failed-model", "outcome": "failure"},
                            {"upstream": "openai/local-model", "outcome": "success"},
                        ]
                    }
                }
            ),
        ),
    )
    result = run_query(db, include_unowned=True, filters={"actual_model": "openai/local-model"})
    assert result["records_total"] == 10005


@pytest.mark.asyncio
async def test_bulk_pricing_uses_native_repository_and_rolls_back_reload_failure(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    before = {"old": {"input_cost_per_token": 1}}
    repository = SimpleNamespace(set_param=AsyncMock())
    native = SimpleNamespace(
        parse_model_cost_map_overrides=lambda value: value,
        _get_prisma_client=lambda: object(),
        load_model_cost_map_overrides=AsyncMock(return_value=before),
        _load_latest_model_cost_map=lambda: {},
        merge_model_cost_map=lambda base, overrides: {**base, **overrides},
        ConfigRepository=lambda prisma: repository,
        _CONFIG_NAME="model_cost_map_overrides",
        _schedule_cluster_reload=AsyncMock(),
        _apply_cost_map=Mock(),
    )
    updates = {"new": {"input_cost_per_token": 2}}
    from litellm.proxy.management_endpoints import model_cost_map_endpoints as endpoint

    for name, value in vars(native).items():
        monkeypatch.setattr(endpoint, name, value)
    assert await endpoint.apply_pricing_import(updates) == 1
    repository.set_param.assert_awaited_once_with("model_cost_map_overrides", {**before, **updates})
    native._apply_cost_map.assert_called_once_with({**before, **updates})
    repository.set_param.reset_mock()
    native._schedule_cluster_reload.side_effect = RuntimeError("reload unavailable")
    with pytest.raises(RuntimeError, match="reload unavailable"):
        await endpoint.apply_pricing_import(updates)
    assert repository.set_param.await_args_list[-1].args == ("model_cost_map_overrides", before)
    native._apply_cost_map.assert_called_with(before)


@pytest.mark.asyncio
async def test_bulk_pricing_rejects_non_master_keys(monkeypatch):
    from types import ModuleType

    proxy = ModuleType("litellm.proxy.proxy_server")
    proxy.__dict__["master_key"] = "sk-test-master"
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy)
    app = FastAPI()
    app.include_router(gateway.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.put(
            "/model/cost_map/overrides/import", json={"data": {"model": {"input_cost_per_token": 1}}}
        )
        assert response.status_code == 403


def test_actual_model_aliases_are_bound_and_intersect_other_filters():
    aliases = ["openai/qwen3.8-flash", "dashscope/qwen3.8-flash", "qwen3.8-flash"]
    sql, values = gateway.build_query(
        query(filters={"actual_model_aliases": json.dumps(aliases), "provider": "dashscope"})
    )
    assert "actual_model = ANY(" in sql
    assert aliases in values
    assert "provider = $" in sql
    assert "openai/qwen3.8-flash" not in sql


@pytest.mark.parametrize("value", ["{}", "[]", "[1]", '[""]', '["a","a"]', '["a","b","c","d","e","f","g","h","i"]'])
def test_actual_model_aliases_reject_invalid_lists(value):
    with pytest.raises(ValueError):
        query(filters={"actual_model_aliases": value})


def test_alias_union_retains_raw_models_and_intersects_provider_in_postgres(db):
    aliases = ["openai/qwen3.8-flash", "dashscope/qwen3.8-flash", "qwen3.8-flash"]
    for request_id, upstream in [
        ("request-1", aliases[0]),
        ("request-2", aliases[1]),
        ("request-3", aliases[2]),
        ("request-4", "other/qwen3.8-flash"),
    ]:
        db.execute(
            'UPDATE "LiteLLM_SpendLogs" SET metadata=%s::jsonb WHERE request_id=%s',
            (json.dumps({"model_info": {"agentos_upstream_model": upstream}}), request_id),
        )
    result = run_query(db, include_unowned=True, filters={"actual_model_aliases": json.dumps(aliases)})
    assert result["records_total"] == 3
    assert {bucket["actual_model"] for bucket in result["buckets"]} == set(aliases)
    assert (
        run_query(
            db,
            include_unowned=True,
            filters={"actual_model_aliases": json.dumps(aliases), "provider": "no-such-provider"},
        )["records_total"]
        == 0
    )

def test_employee_budget_sql_retains_deleted_publication_costs(db):
    db.execute('CREATE TEMP TABLE "LiteLLM_VerificationToken" (token text, user_id text, metadata jsonb)')
    db.execute('CREATE TEMP TABLE "LiteLLM_DeletedVerificationToken" (token text, user_id text, metadata jsonb)')
    db.execute(
        'CREATE TEMP TABLE "LiteLLM_UserTable" (user_id text, spend double precision, budget_duration text, budget_reset_at timestamp)'
    )
    db.execute(
        'CREATE TEMP TABLE "LiteLLM_DailyUserSpend" (user_id text, api_key text, date text, spend double precision, api_requests bigint, prompt_tokens bigint, completion_tokens bigint)'
    )
    db.execute('INSERT INTO "LiteLLM_VerificationToken" VALUES (%s,%s,%s)', ("live", "employee", "{}"))
    metadata = json.dumps({"key_type": "chat_share", "agent_instance_id": "instance"})
    for _ in range(2):
        db.execute('INSERT INTO "LiteLLM_DeletedVerificationToken" VALUES (%s,NULL,%s)', ("deleted", metadata))
    for owner, key, day, cost in [
        ("employee", "live", "2026-11-19", 4),
        ("", "deleted", "2026-11-19", 6),
        ("foreign", "foreign", "2026-11-19", 999),
        ("", "deleted", "2026-10-19", 999),
    ]:
        db.execute('INSERT INTO "LiteLLM_DailyUserSpend" VALUES (%s,%s,%s,%s,1,10,5)', (owner, key, day, cost))
    query = gateway.EmployeeBudgetQuery(
        user_ids=["employee"],
        instance_ids=["instance"],
        start_date="2026-11-01",
        end_date="2026-12-01",
        reset_at="2026-11-30T16:00:00Z",
    )
    sql, values = gateway.employee_budget_query(query)
    params = [values[int(match[1]) - 1] for match in re.finditer(r"\$(\d+)", sql)]
    sql = re.sub(r"\$\d+", "%s", sql)
    assert db.execute(sql, params).fetchone() == (10, 2, 30)
    publication = query.model_copy(update={"publication_type": "chat_share"})
    publication_sql, publication_values = gateway.employee_budget_query(publication)
    publication_params = [publication_values[int(match[1]) - 1] for match in re.finditer(r"\$(\d+)", publication_sql)]
    publication_sql = re.sub(r"\$\d+", "%s", publication_sql)
    assert db.execute(publication_sql, publication_params).fetchone() == (6, 1, 15)
    db.execute('INSERT INTO "LiteLLM_DeletedVerificationToken" SELECT * FROM "LiteLLM_VerificationToken"')
    db.execute('DELETE FROM "LiteLLM_VerificationToken"')
    assert db.execute(sql, params).fetchone() == (10, 2, 30)
    db.execute(
        'INSERT INTO "LiteLLM_UserTable" VALUES (%s,%s,%s,%s)',
        ("employee", 12, "1mo", "2026-11-30 16:00:00"),
    )
    assert db.execute(sql, params).fetchone() == (12, 2, 30)
    assert db.execute(publication_sql, publication_params).fetchone() == (6, 1, 15)
    next_month = query.model_copy(
        update={
            "start_date": gateway.date(2026, 12, 1),
            "end_date": gateway.date(2027, 1, 1),
            "reset_at": gateway.datetime.fromisoformat("2026-12-31T16:00:00+00:00"),
        }
    )
    next_sql, next_values = gateway.employee_budget_query(next_month)
    next_params = tuple(next_values[int(match[1]) - 1] for match in re.finditer(r"\$(\d+)", next_sql))
    assert db.execute(re.sub(r"\$\d+", "%s", next_sql), next_params).fetchone() == (0, 0, 0)


@pytest.mark.asyncio
async def test_employee_budget_route_rejects_non_master_keys_and_validates_scope(monkeypatch):
    from types import ModuleType, SimpleNamespace
    from unittest.mock import AsyncMock

    proxy = ModuleType("litellm.proxy.proxy_server")
    execute = AsyncMock(return_value=[{"total_spend": 10, "total_api_requests": 2, "total_tokens": 30}])
    class DatabaseProxy:
        def __getattr__(self, name):
            if name == "query_raw":
                return execute
            raise AttributeError(name)

    proxy.__dict__.update(master_key="test-master", prisma_client=SimpleNamespace(db=DatabaseProxy()))
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", proxy)
    app = FastAPI()
    app.include_router(gateway.router)
    body = dict(
        user_ids=["employee"],
        instance_ids=["instance"],
        start_date="2026-11-01",
        end_date="2026-12-01",
        reset_at="2026-11-30T16:00:00Z",
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://gateway") as client:
        for auth in (None, "Bearer virtual-key"):
            response = await client.post(
                "/agentos/usage/employee-budget", json=body, headers={"Authorization": auth} if auth else {}
            )
            assert response.status_code == 403
        execute.assert_not_called()
        response = await client.post(
            "/agentos/usage/employee-budget", json=body, headers={"Authorization": "Bearer test-master"}
        )
        assert response.status_code == 200
        assert response.json() == {"total_spend": 10, "total_api_requests": 2, "total_tokens": 30}
        execute.assert_awaited_once()
        for invalid in (
            dict(body, user_ids=[]),
            dict(body, publication_type="profile"),
            dict(body, end_date="2027-01-01"),
        ):
            response = await client.post(
                "/agentos/usage/employee-budget", json=invalid, headers={"Authorization": "Bearer test-master"}
            )
            assert response.status_code == 422


def test_mcp_usage_excludes_discovery_and_separates_llm(db):
    db.execute('ALTER TABLE "LiteLLM_SpendLogs" ADD COLUMN mcp_namespaced_tool_name text')
    db.execute("""INSERT INTO "LiteLLM_SpendLogs"
        (request_id, "startTime", "user", call_type, mcp_namespaced_tool_name, status, spend, request_duration_ms)
        VALUES ('discover', '2026-09-23', 'alice', 'list_mcp_tools', NULL, 'success', 0, 40),
               ('tool', '2026-09-23', 'alice', 'call_mcp_tool', 'wiki/search', 'failure', 0.2, 120),
               ('other', '2026-09-23', 'bob', 'call_mcp_tool', 'other/search', 'success', 1, 10)""")
    mcp = run_query(db, filters={"usage_category": "mcp"}, user_ids=["alice"])
    assert mcp["records_total"] == 1
    [bucket] = mcp["buckets"]
    assert bucket["mcp_namespaced_tool_name"] == "wiki/search"
    assert bucket["metrics"]["failed_requests"] == 1
    assert bucket["metrics"]["duration_sum_ms"] == 120
    assert bucket["metrics"]["spend"] == 0.2
    assert run_query(db, filters={"usage_category": "llm"}, user_ids=["alice"])["records_total"] == 10005
    assert run_query(db, user_ids=["alice"])["records_total"] == 10007
    db.execute("""UPDATE "LiteLLM_SpendLogs" SET status = NULL, request_duration_ms = NULL
                  WHERE request_id = 'tool'""")
    [unknown] = run_query(db, filters={"usage_category": "mcp"}, user_ids=["alice"])["buckets"]
    assert unknown["metrics"]["duration_count"] == 0
    assert unknown["metrics"]["successful_requests"] == unknown["metrics"]["failed_requests"] == 0
