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
