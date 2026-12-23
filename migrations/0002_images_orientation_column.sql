-- Migration 0002 — machine-readable EXIF orientation on images.
--
-- The faces JSON stores boxes in ORIGINAL stored-pixel space (the
-- bytes as written by the camera); the DISPLAY orientation lives in
-- the container's EXIF as a raw value 1-8. That value was previously
-- only reachable as a display string inside the metadata JSON — this
-- dedicated column keeps it next to width/height (which share the
-- same pixel space) and makes it a plain SELECT.
--
-- NO backfill from the metadata JSON: the extractor flattens ALL EXIF
-- fields (primary IFD0 + thumbnail IFD1) into one map keyed by tag
-- name, last writer wins — a thumbnail Orientation can shadow the
-- primary one, and the stored JSON carries no IFD number, so ambiguous
-- rows are undetectable post-hoc. Fresh rows get the real value
-- straight from the primary IFD (metadata::orientation_of_bytes);
-- historical rows stay NULL until the next --create of their tree
-- appends the row again.
--
-- Read the raw value back portably with PIL:
--   Image.open(path).getexif().get(274)   # 274 = the Orientation tag
-- and apply the standard tooling to view upright:
--   ImageOps.exif_transpose(Image.open(path))
ALTER TABLE images ADD COLUMN orientation INTEGER;

-- Belt and braces: values in this column may ONLY come from the
-- primary-IFD extractor at scan time — never from the metadata JSON
-- (the flattened dump cannot tell primary from thumbnail EXIF, so any
-- such value is untrustworthy). A no-op on fresh application (the ADD
-- COLUMN above leaves historical rows NULL); it states the invariant
-- explicitly.
UPDATE images SET orientation = NULL;

-- Surgical scrub of historical metadata. The old extractor flattened
-- ALL EXIF fields — primary AND thumbnail IFD — into one map keyed by
-- tag name, last writer wins. The only tags the thumbnail IFD can
-- carry are the TIFF plumbing set below (+ Orientation), so exactly
-- those keys are untrustworthy in historical rows: a thumbnail copy
-- may have shadowed the primary one and the stored JSON cannot tell
-- which. Everything else (Model, Make, timestamps, GPS, PNG text) is
-- not shadowable and stays. json_remove ignores absent paths: a no-op
-- for rows lacking these keys — including every row written after the
-- extractor stopped reading the thumbnail IFD. The json_valid guard
-- leaves malformed rows untouched (json_remove would raise on them).
-- The next --create of a tree repopulates fresh, trustworthy values.
UPDATE images SET metadata = json_remove(
    metadata,
    '$.exif.Orientation',
    '$.exif.ImageWidth',
    '$.exif.ImageLength',
    '$.exif.BitsPerSample',
    '$.exif.Compression',
    '$.exif.PhotometricInterpretation',
    '$.exif.StripOffsets',
    '$.exif.SamplesPerPixel',
    '$.exif.RowsPerStrip',
    '$.exif.StripByteCounts',
    '$.exif.XResolution',
    '$.exif.YResolution',
    '$.exif.ResolutionUnit',
    '$.exif.JPEGInterchangeFormat',
    '$.exif.JPEGInterchangeFormatLength',
    '$.exif.YCbCrCoefficients',
    '$.exif.YCbCrSubSampling',
    '$.exif.YCbCrPositioning',
    '$.exif.ReferenceBlackWhite'
)
WHERE metadata IS NOT NULL AND json_valid(metadata);
