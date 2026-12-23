-- Migration 0001 — initial (baseline) schema.
--
-- This is the schema imgindex created from its first release up to
-- v0.20.x, before versioned migrations existed. It is idempotent
-- (CREATE ... IF NOT EXISTS) on purpose: databases made by older
-- binaries already contain these objects (their PRAGMA user_version
-- is 0), and applying this migration must be a harmless no-op that
-- simply starts version tracking. Brand-new databases run the very
-- same SQL and land in the same state.
--
-- Apply order is defined in db.rs (migrations()); this file is
-- embedded into the binary at compile time — nothing is read from
-- disk at runtime.

-- Append-only log of scan observations: one row per (file, scan) pair.
-- Every scan run appends a fresh row for each image it found on disk,
-- stamped with scanned_at; rows are never updated or deleted, so the
-- table is the full history across scans. A path's current state is its
-- row with the highest scanned_at.
CREATE TABLE IF NOT EXISTS images (
    -- Surrogate primary key: INTEGER PRIMARY KEY makes it the rowid
    -- alias, so the table's own B-tree is keyed on id — lookups by id
    -- are index seeks and it needs no index of its own. Auto-assigned in
    -- insert order; append inserts are therefore always sequential,
    -- whatever order the rows arrive in.
    id             INTEGER PRIMARY KEY,
    -- Host name of the machine that performed the scan. All rows of one
    -- run share it; with scanned_at it identifies which run on which
    -- box produced a row — one database can be appended from several
    -- machines without ambiguity.
    hostname       TEXT    NOT NULL,
    -- SHA-256 (lowercase hex) of the file's canonical absolute path.
    -- Stable identity of a path across scans: join or diff scans on it,
    -- and combine it with scanned_at for a path's history. NOT unique by
    -- design: the same file appears once per scan that saw it.
    path_hash      TEXT    NOT NULL,
    -- Canonical absolute path as found during the scan.
    path           TEXT    NOT NULL,
    -- SHA-256 (lowercase hex) of the file content. Equal values mean
    -- byte-identical files (duplicate content across paths/scans).
    content_hash   TEXT    NOT NULL,
    -- Mime type sniffed from the file's magic bytes, never from the
    -- extension. Only rows whose bytes proved to be real images are
    -- stored: image/png, image/jpeg, image/webp, ...
    mime_type      TEXT    NOT NULL,
    -- File size in bytes at scan time.
    size_bytes     INTEGER NOT NULL,
    -- Pixel dimensions read from the image header (cheap; no decode).
    -- NOT NULL: a file that passes the magic gate but has an unreadable
    -- header is corrupt and excluded.
    width          INTEGER NOT NULL,
    height         INTEGER NOT NULL,
    -- Creation (birth) time, unix seconds. NULL when the OS/filesystem
    -- cannot provide it (frequent on Linux without statx support).
    created_at     INTEGER,
    -- Last modification time, unix seconds, at scan time.
    modified_at    INTEGER,
    -- Unix seconds of the scan run that inserted this row, captured once
    -- before the scan starts: all rows of one execution share the exact
    -- same value, so it doubles as that scan's grouping key. Rows sharing
    -- the maximum value belong to the most recent scan.
    scanned_at     INTEGER NOT NULL,
    -- Image metadata as a JSON object, NAMESPACED BY SOURCE — not only
    -- EXIF: {"exif": {"Tag": "display value", ...}} holds EXIF from
    -- JPEG/TIFF containers and the Exif/EXIF chunks of PNG/WebP;
    -- {"png_text": {"Keyword": "text", ...}} holds PNG-native text
    -- metadata from tEXt/zTXt/iTXt/tIME chunks. Namespaces appear only
    -- when present; NULL when the file carries neither.
    metadata       TEXT
);

-- Path identity: joins/diffs across scans, history of a single path.
CREATE INDEX IF NOT EXISTS idx_images_path_hash
    ON images(path_hash);
-- Duplicate-content detection (same bytes under several paths/scans).
CREATE INDEX IF NOT EXISTS idx_images_content_hash
    ON images(content_hash);
-- Time-range queries over file modification times.
CREATE INDEX IF NOT EXISTS idx_images_modified_at
    ON images(modified_at);
-- Selecting all rows of a given scan (typically the latest one).
CREATE INDEX IF NOT EXISTS idx_images_scanned_at
    ON images(scanned_at);
