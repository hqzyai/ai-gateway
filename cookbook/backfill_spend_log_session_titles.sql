DO $backfill$
DECLARE
    last_id text;
    batch_size integer;
BEGIN
    LOOP
        WITH batch AS MATERIALIZED (
            SELECT request_id
            FROM "LiteLLM_SpendLogs"
            WHERE (last_id IS NULL OR request_id > last_id)
              AND (metadata IS NULL OR jsonb_typeof(metadata) = 'object')
              AND metadata->>'_session_title_resolved' IS DISTINCT FROM 'true'
            ORDER BY request_id
            LIMIT 250
            FOR UPDATE
        ), updated AS (
            UPDATE "LiteLLM_SpendLogs" AS logs
            SET metadata = COALESCE(metadata, '{}'::jsonb) || jsonb_build_object(
                '_session_title_resolved', true,
                'session_title', LEFT(COALESCE(
                    NULLIF(metadata->>'session_title', ''),
                    NULLIF(metadata->>'agentos_session_title', ''),
                    NULLIF(proxy_server_request #>> '{metadata,agentos_session_title}', ''),
                    NULLIF(proxy_server_request #>> '{metadata,session_title}', ''),
                    NULLIF(proxy_server_request #>> '{metadata,requester_metadata,agentos_session_title}', ''),
                    NULLIF(proxy_server_request #>> '{body,metadata,agentos_session_title}', '')
                ), 200)
            )
            FROM batch
            WHERE logs.request_id = batch.request_id
            RETURNING logs.request_id
        )
        SELECT max(request_id), count(*) INTO last_id, batch_size FROM updated;
        EXIT WHEN batch_size = 0;
        COMMIT;
    END LOOP;
END
$backfill$;
