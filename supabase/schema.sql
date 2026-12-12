CREATE TABLE IF NOT EXISTS analyses (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id TEXT DEFAULT 'demo-user',
    file_name TEXT,
    kpis JSONB,
    channel_breakdown JSONB,
    insights JSONB,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

ALTER TABLE analyses ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS "allow all" ON analyses;
CREATE POLICY "allow all" ON analyses FOR ALL USING (true) WITH CHECK (true);
GRANT ALL ON TABLE analyses TO anon, authenticated;

CREATE TABLE IF NOT EXISTS applied_recommendations (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id TEXT DEFAULT 'demo-user',
    recommendation_id TEXT,
    title TEXT,
    channel TEXT,
    action TEXT,
    priority TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

ALTER TABLE applied_recommendations ENABLE ROW LEVEL SECURITY;
DROP POLICY IF EXISTS "allow all" ON applied_recommendations;
CREATE POLICY "allow all" ON applied_recommendations FOR ALL USING (true) WITH CHECK (true);
GRANT ALL ON TABLE applied_recommendations TO anon, authenticated;

DO $$
DECLARE
    sequence_name REGCLASS;
BEGIN
    sequence_name := pg_get_serial_sequence('public.analyses', 'id');
    IF sequence_name IS NOT NULL THEN
        EXECUTE format('GRANT USAGE, SELECT ON SEQUENCE %s TO anon, authenticated', sequence_name);
    END IF;

    sequence_name := pg_get_serial_sequence('public.applied_recommendations', 'id');
    IF sequence_name IS NOT NULL THEN
        EXECUTE format('GRANT USAGE, SELECT ON SEQUENCE %s TO anon, authenticated', sequence_name);
    END IF;
END
$$;
