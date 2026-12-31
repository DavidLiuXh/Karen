"""Fail-closed normalization of non-semantic model transport extras."""
from dynamic_graph.graph.schemas import SchemaError, validate_value


def remove_nonsemantic_output_extras(payload, schema):
    """Remove only meaningless root extras from an already valid business result.

    A null undeclared property carries no value. The exact JSON response-format
    discriminator is transport metadata, not business content. Never delete
    meaningful text, nested data, declared fields or missing required values.
    The engine still validates the original contract, and raw provider responses
    are logged by the observed client before this adapter.
    """
    if (not isinstance(payload, dict) or not isinstance(schema, dict)
            or schema.get("type") != "object" or schema.get("additionalProperties") is not False
            or not isinstance(schema.get("properties"), dict)):
        return payload, []
    properties = set(schema["properties"])
    extras = set(payload) - properties
    # The transport discriminator is unambiguous on a standard evidence or
    # delivery envelope, not on an arbitrary domain-specific classifier where
    # a "type" value could itself be a substantive finding.
    evidence_envelope = {"evidence", "limitations"} <= properties <= {
        "answer", "evidence", "limitations",
    }
    if not extras or any(
        payload[key] is not None and not (
            evidence_envelope and key == "type" and payload[key] == "json_object"
        )
        for key in extras
    ):
        return payload, []
    projected = {key: value for key, value in payload.items() if key not in extras}
    try:
        validate_value(schema, projected)
    except (SchemaError, TypeError, ValueError):
        return payload, []
    return projected, sorted(extras)
