"""Explicitly versioned, lossless experimental wire for VERIFY evidence."""

import json

COMPACT_V1 = "compact_v1"

_RECORD_DEFAULTS = {
    "layer": "m1",
    "verification_state": "supported",
    "valid_from": None,
    "valid_to": None,
    "supersedes": [],
    "corrects": [],
    "conflict_group_id": None,
    "related_memory_ids": [],
    "event_kind": "",
    "facts": [],
}

_SOURCE_DEFAULTS = {
    "storage_state": "persisted",
    "quote_truncated": False,
}


def _project(values, defaults):
    return {key: value for key, value in values.items() if key not in defaults or defaults[key] != value}


def compact_existing(rows):
    """Keep all facts and source identities; move uniform defaults to a header.

    Only omit a key if it is present with the same value in *every* applicable
    row. Missing and null values (notably quote_truncated for non-text sources)
    must remain distinct when a consumer expands the wire representation.
    """
    def uniform_defaults(items, defaults):
        return {
            k: v for k, v in defaults.items()
            if items and all(k in item and type(item[k]) is type(v) and item[k] == v for item in items)
        }

    row_defaults = uniform_defaults(rows, _RECORD_DEFAULTS)
    source_defaults = uniform_defaults(
        [source for row in rows for source in row["sources"]], _SOURCE_DEFAULTS,
    )
    return {
        "existing_encoding": {"version": COMPACT_V1, "records": row_defaults, "sources": source_defaults},
        "existing": [
            {**_project(row, row_defaults),
             "sources": [_project(source, source_defaults) for source in row["sources"]]}
            for row in rows
        ],
    }


def verifier_wire_bytes(instruction, inputs):
    """Count bytes using the model adapter's exact JSON message framing."""
    return len(json.dumps(
        {"task_instruction": instruction, "input_data": inputs}, ensure_ascii=False, allow_nan=False,
    ).encode("utf-8"))

PREFIX_V2 = "prefix_v2"
_ABSENT = "$karen_absent"


def _fixed_projection(row, defaults):
    if _ABSENT in row:
        raise ValueError("reserved verifier wire field")
    missing = [key for key in defaults if key not in row]
    projected = {key: value for key, value in row.items()
                 if key not in defaults or type(value) is not type(defaults[key]) or value != defaults[key]}
    if missing:
        projected[_ABSENT] = missing
    return projected


def _fixed_restore(row, defaults):
    missing = row.get(_ABSENT, [])
    if not isinstance(missing, list) or not set(missing) <= defaults.keys() or (
        set(missing) & row.keys()
    ):
        raise ValueError("invalid missing field declaration")
    return {**{key: value for key, value in defaults.items() if key not in missing},
            **{key: value for key, value in row.items() if key != _ABSENT}}


def restore_prefix_existing(wire):
    header = wire["existing_encoding"]
    if header["version"] != PREFIX_V2:
        raise ValueError("unknown verifier wire")
    restored = {}
    for row in wire["existing"]:
        full = _fixed_restore(row, header["records"])
        full["sources"] = [_fixed_restore(source, header["sources"]) for source in full["sources"]]
        mid = full["memory_id"]
        if mid in restored:
            raise ValueError("duplicate verifier record")
        restored[mid] = full
    order = wire["existing_original_order"]
    if len(order) != len(restored) or set(order) != restored.keys():
        raise ValueError("invalid verifier record order")
    return [restored[mid] for mid in order]


def prefix_existing(inputs, previous_rows=()):
    """Use only currently authorized rows, preserving the previous exact prefix.

    All source/temporal/version fields are recoverable. Keep the original
    relevance ordering separately, and place stable rows before volatile
    candidates/events. Previous rows influence ordering only; never supply data.
    """
    rows = inputs.get("existing")
    if (not isinstance(rows, list) or not rows
            or {"existing_encoding", "existing_original_order"} & inputs.keys()):
        return None
    try:
        by_id = {row["memory_id"]: row for row in rows}
        if len(by_id) != len(rows) or not all(isinstance(mid, str) for mid in by_id):
            return None
        order = list(by_id)
        cached = []
        for old in previous_rows:
            mid = old["memory_id"]
            if mid in by_id and by_id[mid] == old and mid not in cached:
                cached.append(mid)
        ordered = [by_id[mid] for mid in (*cached, *(mid for mid in order if mid not in cached))]
        wire = {
            "existing_encoding": {"version": PREFIX_V2, "records": _RECORD_DEFAULTS,
                                  "sources": _SOURCE_DEFAULTS},
            "existing": [{**_fixed_projection(row, _RECORD_DEFAULTS),
                          "sources": [_fixed_projection(source, _SOURCE_DEFAULTS) for source in row["sources"]]}
                         for row in ordered],
            "existing_original_order": order,
            **{key: value for key, value in inputs.items() if key != "existing"},
        }
        if restore_prefix_existing(wire) != rows:
            return None
    except (KeyError, TypeError, ValueError):
        return None
    return wire, ordered
