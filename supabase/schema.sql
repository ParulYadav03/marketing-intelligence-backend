-- Keep this schema aligned with the frontend's supabase/schema.sql.
-- Policies are permissive for synthetic demo data only.
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS public.uploaded_files (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_size INTEGER,
    file_content TEXT,
    file_type TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.analyses (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL,
    file_name TEXT,
    summary JSONB,
    insights JSONB,
    recommendations JSONB,
    raw_response JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE public.analyses ADD COLUMN IF NOT EXISTS user_id TEXT;
ALTER TABLE public.analyses ADD COLUMN IF NOT EXISTS file_name TEXT;
ALTER TABLE public.analyses ADD COLUMN IF NOT EXISTS summary JSONB;
ALTER TABLE public.analyses ADD COLUMN IF NOT EXISTS insights JSONB;
ALTER TABLE public.analyses ADD COLUMN IF NOT EXISTS recommendations JSONB;
ALTER TABLE public.analyses ADD COLUMN IF NOT EXISTS raw_response JSONB;
ALTER TABLE public.analyses ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ DEFAULT NOW();

DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'analyses' AND column_name = 'kpis'
    ) AND EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = 'analyses' AND column_name = 'channel_breakdown'
    ) THEN
        EXECUTE $migration$
            UPDATE public.analyses
            SET summary = jsonb_build_object(
                    'kpis', kpis,
                    'channel_breakdown', channel_breakdown
                ),
                raw_response = jsonb_build_object(
                    'kpis', kpis,
                    'channel_breakdown', channel_breakdown,
                    'insights', insights
                )
            WHERE summary IS NULL
        $migration$;
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS public.recommendations_state (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL,
    recommendation_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('applied', 'dismissed')),
    recommendation JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, recommendation_id)
);

CREATE TABLE IF NOT EXISTS public.recommendation_decisions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id TEXT NOT NULL DEFAULT 'demo-user',
    analysis_id TEXT NOT NULL,
    recommendation_id TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('approved', 'rejected', 'later')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, analysis_id, recommendation_id)
);

DO $$
BEGIN
    IF to_regclass('public.applied_recommendations') IS NOT NULL THEN
        INSERT INTO public.recommendations_state (
            user_id,
            recommendation_id,
            status,
            recommendation,
            created_at,
            updated_at
        )
        SELECT
            COALESCE(user_id, 'demo-user'),
            recommendation_id,
            'applied',
            jsonb_strip_nulls(jsonb_build_object(
                'title', title,
                'channel', channel,
                'action', action,
                'priority', priority
            )),
            COALESCE(created_at, NOW()),
            COALESCE(created_at, NOW())
        FROM public.applied_recommendations
        WHERE recommendation_id IS NOT NULL
        ON CONFLICT (user_id, recommendation_id) DO NOTHING;
    END IF;
END
$$;

CREATE TABLE IF NOT EXISTS public.analyses_history (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    market TEXT,
    file_name TEXT,
    kpis JSONB,
    recommendations JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_uploaded_files_user_created_at
    ON public.uploaded_files (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_user_created_at
    ON public.analyses (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_recommendations_state_user
    ON public.recommendations_state (user_id, recommendation_id);
CREATE INDEX IF NOT EXISTS idx_recommendation_decisions_analysis
    ON public.recommendation_decisions (user_id, analysis_id);
CREATE INDEX IF NOT EXISTS idx_analyses_history_created_at
    ON public.analyses_history (created_at DESC);

ALTER TABLE public.uploaded_files ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.analyses ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.recommendations_state ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.recommendation_decisions ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.analyses_history ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "anon_select_uploaded_files" ON public.uploaded_files;
DROP POLICY IF EXISTS "anon_insert_uploaded_files" ON public.uploaded_files;
DROP POLICY IF EXISTS "anon_update_uploaded_files" ON public.uploaded_files;
DROP POLICY IF EXISTS "anon_delete_uploaded_files" ON public.uploaded_files;
DROP POLICY IF EXISTS "anon_select_analyses" ON public.analyses;
DROP POLICY IF EXISTS "anon_insert_analyses" ON public.analyses;
DROP POLICY IF EXISTS "anon_update_analyses" ON public.analyses;
DROP POLICY IF EXISTS "anon_delete_analyses" ON public.analyses;
DROP POLICY IF EXISTS "anon_select_recommendations_state" ON public.recommendations_state;
DROP POLICY IF EXISTS "anon_insert_recommendations_state" ON public.recommendations_state;
DROP POLICY IF EXISTS "anon_update_recommendations_state" ON public.recommendations_state;
DROP POLICY IF EXISTS "anon_delete_recommendations_state" ON public.recommendations_state;
DROP POLICY IF EXISTS "anon_select_recommendation_decisions" ON public.recommendation_decisions;
DROP POLICY IF EXISTS "anon_insert_recommendation_decisions" ON public.recommendation_decisions;
DROP POLICY IF EXISTS "anon_update_recommendation_decisions" ON public.recommendation_decisions;
DROP POLICY IF EXISTS "anon_delete_recommendation_decisions" ON public.recommendation_decisions;
DROP POLICY IF EXISTS "anon_select_analyses_history" ON public.analyses_history;
DROP POLICY IF EXISTS "anon_insert_analyses_history" ON public.analyses_history;
DROP POLICY IF EXISTS "anon_update_analyses_history" ON public.analyses_history;
DROP POLICY IF EXISTS "anon_delete_analyses_history" ON public.analyses_history;

CREATE POLICY "anon_select_uploaded_files" ON public.uploaded_files FOR SELECT TO anon USING (true);
CREATE POLICY "anon_insert_uploaded_files" ON public.uploaded_files FOR INSERT TO anon WITH CHECK (true);
CREATE POLICY "anon_update_uploaded_files" ON public.uploaded_files FOR UPDATE TO anon USING (true) WITH CHECK (true);
CREATE POLICY "anon_delete_uploaded_files" ON public.uploaded_files FOR DELETE TO anon USING (true);
CREATE POLICY "anon_select_analyses" ON public.analyses FOR SELECT TO anon USING (true);
CREATE POLICY "anon_insert_analyses" ON public.analyses FOR INSERT TO anon WITH CHECK (true);
CREATE POLICY "anon_update_analyses" ON public.analyses FOR UPDATE TO anon USING (true) WITH CHECK (true);
CREATE POLICY "anon_delete_analyses" ON public.analyses FOR DELETE TO anon USING (true);
CREATE POLICY "anon_select_recommendations_state" ON public.recommendations_state FOR SELECT TO anon USING (true);
CREATE POLICY "anon_insert_recommendations_state" ON public.recommendations_state FOR INSERT TO anon WITH CHECK (true);
CREATE POLICY "anon_update_recommendations_state" ON public.recommendations_state FOR UPDATE TO anon USING (true) WITH CHECK (true);
CREATE POLICY "anon_delete_recommendations_state" ON public.recommendations_state FOR DELETE TO anon USING (true);
CREATE POLICY "anon_select_recommendation_decisions" ON public.recommendation_decisions FOR SELECT TO anon USING (true);
CREATE POLICY "anon_insert_recommendation_decisions" ON public.recommendation_decisions FOR INSERT TO anon WITH CHECK (true);
CREATE POLICY "anon_update_recommendation_decisions" ON public.recommendation_decisions FOR UPDATE TO anon USING (true) WITH CHECK (true);
CREATE POLICY "anon_delete_recommendation_decisions" ON public.recommendation_decisions FOR DELETE TO anon USING (true);
CREATE POLICY "anon_select_analyses_history" ON public.analyses_history FOR SELECT TO anon USING (true);
CREATE POLICY "anon_insert_analyses_history" ON public.analyses_history FOR INSERT TO anon WITH CHECK (true);
CREATE POLICY "anon_update_analyses_history" ON public.analyses_history FOR UPDATE TO anon USING (true) WITH CHECK (true);
CREATE POLICY "anon_delete_analyses_history" ON public.analyses_history FOR DELETE TO anon USING (true);
