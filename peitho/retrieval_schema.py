"""Derived state kept separate from the authoritative evidence archive."""

RETRIEVAL_SCHEMA = """
CREATE INDEX posts_retrieval_date ON posts(published_on, id);
CREATE TABLE post_tag_state (
    post_id INTEGER PRIMARY KEY REFERENCES posts(id) ON DELETE CASCADE,
    revision INTEGER NOT NULL DEFAULT 1,
    tagged_revision INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending'
);
CREATE INDEX tag_state_pending ON post_tag_state(post_id) WHERE tagged_revision < revision;
CREATE TABLE automatic_tags (
    post_id INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    tag_id TEXT NOT NULL,
    label TEXT NOT NULL,
    kind TEXT NOT NULL,
    passage_id INTEGER NOT NULL REFERENCES passages(id) ON DELETE CASCADE,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    PRIMARY KEY (post_id, tag_id, passage_id)
);
CREATE INDEX automatic_tag_lookup ON automatic_tags(tag_id, post_id);
CREATE INDEX automatic_tag_evidence ON automatic_tags(passage_id);
CREATE TABLE tag_overrides (
    post_id INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    tag_id TEXT NOT NULL,
    label TEXT,
    PRIMARY KEY (post_id, tag_id)
);
CREATE INDEX tag_override_lookup ON tag_overrides(tag_id, post_id);

CREATE TABLE embedding_pending (
    passage_id INTEGER PRIMARY KEY REFERENCES passages(id) ON DELETE CASCADE,
    next_window INTEGER NOT NULL DEFAULT 0,
    model TEXT
);
CREATE TABLE embedding_vectors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    passage_id INTEGER NOT NULL REFERENCES passages(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    window INTEGER NOT NULL,
    start_char INTEGER NOT NULL,
    end_char INTEGER NOT NULL,
    vector BLOB NOT NULL CHECK(length(vector)=1536),
    UNIQUE (passage_id, model, window)
);
CREATE INDEX embedding_model_scan ON embedding_vectors(model,id);
CREATE TABLE embedding_models (model TEXT PRIMARY KEY);
CREATE TABLE embedding_state (slot INTEGER PRIMARY KEY CHECK(slot=1), model TEXT NOT NULL, enrolled_through INTEGER NOT NULL DEFAULT 0);
CREATE TABLE vector_generations (
    slot INTEGER PRIMARY KEY CHECK(slot IN (1,2)),
    name TEXT NOT NULL,
    model TEXT NOT NULL,
    through_id INTEGER NOT NULL,
    vectors INTEGER NOT NULL,
    digest TEXT NOT NULL
);

CREATE TRIGGER posts_seed_tags AFTER INSERT ON posts BEGIN
    INSERT INTO post_tag_state (post_id) VALUES (new.id);
END;
CREATE TRIGGER passages_seed_retrieval AFTER INSERT ON passages BEGIN
    INSERT INTO embedding_pending (passage_id) VALUES (new.id);
    UPDATE post_tag_state SET revision=revision+1 WHERE post_id=new.post_id;
END;
CREATE TRIGGER passages_refresh_tags AFTER DELETE ON passages BEGIN
    UPDATE post_tag_state SET revision=revision+1 WHERE post_id=old.post_id;
END;
CREATE TRIGGER media_refresh_tags AFTER UPDATE OF status ON media
WHEN (old.status IN ('recognized','transcribed')) != (new.status IN ('recognized','transcribed'))
BEGIN
    UPDATE post_tag_state SET revision=revision+1 WHERE post_id=new.post_id;
END;

INSERT INTO post_tag_state (post_id) SELECT id FROM posts;
"""
