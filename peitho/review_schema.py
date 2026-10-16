"""Versioned findings and a shared cursor for source changes."""

REVIEW_SCHEMA = """
CREATE TABLE review_clock (slot INTEGER PRIMARY KEY CHECK(slot=1), revision INTEGER NOT NULL);
INSERT INTO review_clock SELECT 1, COALESCE(MAX(id),0) FROM posts;
CREATE TABLE review_sources (
    post_id INTEGER PRIMARY KEY REFERENCES posts(id) ON DELETE CASCADE,
    revision INTEGER NOT NULL UNIQUE
);
INSERT INTO review_sources SELECT id, id FROM posts;

CREATE TRIGGER review_post_added AFTER INSERT ON posts BEGIN
    UPDATE review_clock SET revision=revision+1 WHERE slot=1;
    INSERT INTO review_sources SELECT new.id, revision FROM review_clock WHERE slot=1;
END;
CREATE TRIGGER review_metadata_changed AFTER UPDATE OF published_on, permalink, post_type ON posts
WHEN old.published_on IS NOT new.published_on OR old.permalink IS NOT new.permalink
    OR old.post_type IS NOT new.post_type
BEGIN
    UPDATE review_clock SET revision=revision+1 WHERE slot=1;
    UPDATE review_sources SET revision=(SELECT revision FROM review_clock WHERE slot=1)
    WHERE post_id=new.id;
END;
CREATE TRIGGER review_evidence_changed AFTER UPDATE OF revision ON post_tag_state
WHEN new.revision<>old.revision
BEGIN
    UPDATE review_clock SET revision=revision+1 WHERE slot=1;
    UPDATE review_sources SET revision=(SELECT revision FROM review_clock WHERE slot=1)
    WHERE post_id=new.post_id;
END;

CREATE TABLE brand_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    public_id TEXT NOT NULL UNIQUE,
    version INTEGER NOT NULL DEFAULT 1,
    scanned_through INTEGER NOT NULL DEFAULT 0,
    config TEXT NOT NULL
);
CREATE TABLE findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    public_id TEXT NOT NULL UNIQUE,
    profile_id INTEGER NOT NULL REFERENCES brand_profiles(id) ON DELETE CASCADE,
    post_id INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    brand_key TEXT NOT NULL,
    tier TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    profile_version INTEGER NOT NULL,
    source_revision INTEGER NOT NULL,
    signature TEXT NOT NULL,
    snapshot TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    UNIQUE(profile_id, post_id, brand_key)
);
CREATE INDEX findings_profile_cursor ON findings(profile_id,id);
CREATE INDEX findings_post_fk ON findings(post_id);
CREATE TABLE finding_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    finding_id INTEGER NOT NULL REFERENCES findings(id) ON DELETE CASCADE,
    finding_version INTEGER NOT NULL,
    action TEXT NOT NULL,
    note TEXT NOT NULL,
    effective_tier TEXT NOT NULL,
    created_at TEXT NOT NULL,
    snapshot TEXT NOT NULL
);
CREATE INDEX finding_reviews_history ON finding_reviews(finding_id,id);
"""
