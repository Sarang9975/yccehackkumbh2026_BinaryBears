-- Native PostgreSQL 16+ Reference Schema for AegisSci Scientific Research Platform
-- Matches SQLAlchemy 2.0 ORM in platform/backend/db/models.py

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id VARCHAR(64) PRIMARY KEY,
    slug VARCHAR(128) NOT NULL UNIQUE,
    name VARCHAR(256) NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    organism VARCHAR(256) NOT NULL DEFAULT 'Unspecified',
    source_uri VARCHAR(512) NOT NULL DEFAULT '',
    source_license VARCHAR(128) NOT NULL DEFAULT 'Unspecified',
    tags_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_datasets_slug ON datasets (slug);

CREATE TABLE IF NOT EXISTS dataset_versions (
    version_id VARCHAR(64) PRIMARY KEY,
    dataset_id VARCHAR(64) NOT NULL REFERENCES datasets(dataset_id) ON DELETE CASCADE,
    version_number INTEGER NOT NULL,
    parent_version_id VARCHAR(64) NULL REFERENCES dataset_versions(version_id) ON DELETE SET NULL,
    content_sha256 VARCHAR(64) NOT NULL,
    detected_alphabet VARCHAR(32) NOT NULL,
    record_count INTEGER NOT NULL,
    duplicate_sequence_count INTEGER NOT NULL DEFAULT 0,
    change_note TEXT NOT NULL DEFAULT 'Initial ingest',
    source_filename VARCHAR(256) NOT NULL DEFAULT '',
    summary_metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    records_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    validation_warnings_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    rocrate_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    elsig_node_id VARCHAR(96) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_dataset_version_number UNIQUE (dataset_id, version_number)
);

CREATE INDEX IF NOT EXISTS ix_dataset_versions_dataset_id ON dataset_versions (dataset_id);
CREATE INDEX IF NOT EXISTS ix_dataset_versions_sha256 ON dataset_versions (content_sha256);

CREATE TABLE IF NOT EXISTS simulation_runs (
    run_id VARCHAR(64) PRIMARY KEY,
    run_hash VARCHAR(64) NOT NULL,
    system_id VARCHAR(64) NOT NULL,
    label VARCHAR(256) NOT NULL DEFAULT '',
    method VARCHAR(32) NOT NULL,
    rtol DOUBLE PRECISION NOT NULL,
    atol DOUBLE PRECISION NOT NULL,
    epistemic_status VARCHAR(48) NOT NULL DEFAULT 'COMPUTATIONAL_VERIFIED',
    parameters_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    initial_conditions_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    t_span_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    solver_stats_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary_metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    validation_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    elapsed_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    elsig_node_id VARCHAR(96) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_simulation_runs_system_created ON simulation_runs (system_id, created_at DESC);
CREATE INDEX IF NOT EXISTS ix_simulation_runs_hash ON simulation_runs (run_hash);

CREATE TABLE IF NOT EXISTS evidence_nodes (
    node_id VARCHAR(96) PRIMARY KEY,
    node_type VARCHAR(32) NOT NULL,
    title VARCHAR(320) NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    epistemic_status VARCHAR(48) NOT NULL,
    confidence DOUBLE PRECISION NOT NULL DEFAULT 0.8 CHECK (confidence >= 0.0 AND confidence <= 1.0),
    uncertainty DOUBLE PRECISION NOT NULL DEFAULT 0.2 CHECK (uncertainty >= 0.0 AND uncertainty <= 1.0),
    source_uri VARCHAR(512) NOT NULL DEFAULT '',
    citation_key VARCHAR(128) NOT NULL DEFAULT '',
    license VARCHAR(128) NOT NULL DEFAULT 'Unspecified',
    artifact_ref_id VARCHAR(96) NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_evidence_nodes_type_status ON evidence_nodes (node_type, epistemic_status);
CREATE INDEX IF NOT EXISTS ix_evidence_nodes_metadata_gin ON evidence_nodes USING GIN (metadata_json);

CREATE TABLE IF NOT EXISTS evidence_edges (
    edge_id VARCHAR(96) PRIMARY KEY,
    source_node_id VARCHAR(96) NOT NULL REFERENCES evidence_nodes(node_id) ON DELETE CASCADE,
    target_node_id VARCHAR(96) NOT NULL REFERENCES evidence_nodes(node_id) ON DELETE CASCADE,
    relation_type VARCHAR(40) NOT NULL,
    weight DOUBLE PRECISION NOT NULL DEFAULT 0.85 CHECK (weight >= 0.0 AND weight <= 1.0),
    rationale TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_evidence_edge_triple UNIQUE (source_node_id, target_node_id, relation_type)
);

CREATE INDEX IF NOT EXISTS ix_evidence_edges_source ON evidence_edges (source_node_id);
CREATE INDEX IF NOT EXISTS ix_evidence_edges_target ON evidence_edges (target_node_id);

CREATE TABLE IF NOT EXISTS verified_references (
    ref_id VARCHAR(96) PRIMARY KEY,
    category VARCHAR(48) NOT NULL,
    title VARCHAR(360) NOT NULL,
    authors_or_org VARCHAR(256) NOT NULL,
    year INTEGER NULL,
    identifier VARCHAR(160) NOT NULL DEFAULT '',
    url VARCHAR(512) NOT NULL,
    license VARCHAR(160) NOT NULL DEFAULT 'Unspecified',
    commercial_use_status VARCHAR(128) NOT NULL DEFAULT 'Verify terms',
    notes TEXT NOT NULL DEFAULT '',
    verified_at VARCHAR(32) NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS ix_verified_references_category ON verified_references (category);

