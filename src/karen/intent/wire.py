"""Conservative wire projections and structural repair for model requests."""

import json
from collections import Counter
from copy import deepcopy

_TABLE = "$karen_shared_text"
_REF = "$karen_text_ref"
_MIN_TEXT_BYTES = 256
_MIN_GAIN_BYTES = 1024
_MAX_DEPTH = 48
_MAX_ENTRIES = 64


def _wire_bytes(value):
    # Measure UTF-8 JSON bytes only; the provider's token count is authoritative.
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode())


def compact_repeated_text(payload, *, instruction_bytes=0):
    """Return an exact string-table representation only when it is smaller."""
    if not isinstance(payload, dict):
        return None
    counts = Counter()

    def scan(value, depth=0):
        if depth > _MAX_DEPTH:
            raise ValueError("request nesting exceeds wire limit")
        if isinstance(value, str):
            if len(value.encode()) >= _MIN_TEXT_BYTES:
                counts[value] += 1
        elif isinstance(value, list):
            for part in value:
                scan(part, depth + 1)
        elif isinstance(value, dict):
            # Do not reinterpret reserved fields already present in input.
            if _TABLE in value or _REF in value:
                raise ValueError("reserved wire field")
            for part in value.values():
                scan(part, depth + 1)

    def pack(value):
        if isinstance(value, str) and value in ids:
            return {_REF: ids[value]}
        if isinstance(value, list):
            return [pack(part) for part in value]
        if isinstance(value, dict):
            return {k: pack(v) for k, v in value.items()}
        return value

    try:
        scan(payload)
        ranked = sorted(
            ((value, count) for value, count in counts.items() if count > 1),
            key=lambda item: -(len(item[0].encode()) * (item[1] - 1)),
        )[:_MAX_ENTRIES]
        if not ranked:
            return None
        ids = {value: str(i) for i, (value, _) in enumerate(ranked, 1)}
        compact = {_TABLE: {name: value for value, name in ids.items()}, **pack(payload)}
        raw_size, compact_size = _wire_bytes(payload), _wire_bytes(compact) + instruction_bytes
        if raw_size - compact_size < _MIN_GAIN_BYTES or expand_repeated_text(compact) != payload:
            return None
    except (ValueError, TypeError, RecursionError):
        return None
    return compact, raw_size, compact_size


def expand_repeated_text(payload):
    """Validate the exact reference encoding and restore original field values."""
    table = payload[_TABLE]

    def restore(value):
        if isinstance(value, list):
            return [restore(part) for part in value]
        if isinstance(value, dict):
            if _REF in value:
                if value.keys() != {_REF} or not isinstance(table[value[_REF]], str):
                    raise ValueError("invalid text reference")
                return table[value[_REF]]
            return {k: restore(v) for k, v in value.items()}
        return value

    return {k: restore(v) for k, v in payload.items() if k != _TABLE}


def includes_wire_marker(value):
    """Never let transport-only marker syntax reach a verdict or user reply."""
    if isinstance(value, str):
        return _TABLE in value or _REF in value
    if isinstance(value, list):
        return any(includes_wire_marker(item) for item in value)
    if isinstance(value, dict):
        return any(includes_wire_marker(key) or includes_wire_marker(item) for key, item in value.items())
    return False


def relocate_extra_field(payload, errors, schema):
    """Move one misplaced field only to a uniquely declaring child object.

    This helper never guesses a new value, overwrites a value, drops a field, or
    chooses an unspecified union branch. Callers must re-run their full validators.
    """
    if len(errors) != 1 or errors[0].get("type") != "extra_forbidden":
        return None
    path = errors[0].get("path")
    if not isinstance(path, list) or not 2 <= len(path) <= 12 or not isinstance(path[-1], str):
        return None
    definitions = schema.get("$defs", {})
    candidate = deepcopy(payload)
    value, field_schema = candidate, schema

    def resolve(node, item):
        tag = None
        for _ in range(12):
            if "$ref" in node:
                ref = node["$ref"]
                if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
                    raise ValueError("unexpected schema reference")
                node = definitions[ref.removeprefix("#/$defs/")]
                continue
            if choices := node.get("discriminator"):
                tag = item[choices["propertyName"]]
                if not isinstance(tag, str):
                    raise ValueError("unexpected discriminator")
                node = {"$ref": choices["mapping"][tag]}
                continue
            if not isinstance(node, dict) or "anyOf" in node or "oneOf" in node or "allOf" in node:
                raise ValueError("ambiguous schema branch")
            return node, tag
        raise ValueError("schema reference limit")

    try:
        i = 0
        while i < len(path) - 1:
            part = path[i]
            field_schema, tag = resolve(field_schema, value)
            if tag is not None and part == tag:
                i += 1
                if i == len(path) - 1:
                    break
                part = path[i]
            if isinstance(value, dict) and isinstance(part, str):
                field_schema = field_schema["properties"][part]
                value = value[part]
            elif isinstance(value, list) and type(part) is int and 0 <= part < len(value):
                field_schema = field_schema["items"]
                value = value[part]
            else:
                return None
            i += 1
        field_schema, _ = resolve(field_schema, value)
        name = path[-1]
        if not isinstance(value, dict) or name not in value or name in field_schema.get("properties", {}):
            return None
        destinations = []
        for key, child_schema in field_schema.get("properties", {}).items():
            child = value.get(key)
            if not isinstance(child, dict):
                continue
            try:
                child_schema, _ = resolve(child_schema, child)
            except (ValueError, KeyError, TypeError):
                # Cannot exclude a competing declaration in this object.
                return None
            if name in child_schema.get("properties", {}):
                destinations.append(child)
        if len(destinations) != 1 or name in destinations[0]:
            return None
        destinations[0][name] = value.pop(name)
    except (IndexError, KeyError, TypeError, ValueError, RecursionError):
        return None
    return candidate
