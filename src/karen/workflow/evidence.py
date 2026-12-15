"""Bound recorded evidence without discarding large-artifact provenance."""

import hashlib

from dynamic_graph.graph.schemas import canonical as encode

from .contracts import CriterionEvidence


def anchors(value):
    found = []

    def visit(item):
        if isinstance(item, str) and 4 <= len(item) <= 160 and item not in found:
            found.append(item)
        elif isinstance(item, dict):
            for child in item.values():
                if len(found) >= 96:
                    break
                visit(child)
        elif isinstance(item, list):
            for child in item[:32]:
                if len(found) >= 96:
                    break
                visit(child)

    visit(value)
    return found[:96]


def project(value, terms, *, depth=0):
    if depth >= 10:
        return {"truncated": True, "reason": "depth_budget"}
    if isinstance(value, str) and len(value) > 8192:
        excerpts = []
        for term in terms:
            start = value.find(term)
            if start >= 0:
                excerpts.append(
                    {
                        "match": term,
                        "offset": start,
                        "text": value[max(0, start - 100) : start + len(term) + 160],
                    }
                )
                if len(excerpts) == 12:
                    break
        return {
            "truncated": True,
            "preview": value[:2048],
            "tail": value[-1024:],
            "bytes": len(value.encode()),
            "sha256": hashlib.sha256(value.encode()).hexdigest(),
            "excerpts": excerpts,
        }
    if isinstance(value, dict):
        result = {
            key: project(child, terms, depth=depth + 1) for key, child in list(value.items())[:64]
        }
        if len(value) > 64:
            result["_truncated_fields"] = True
        return result
    if isinstance(value, list):
        return [project(child, terms, depth=depth + 1) for child in value[:32]] + (
            [{"truncated": True, "reason": "list_budget"}] if len(value) > 32 else []
        )
    return value


def project_artifacts(documents, outputs):
    terms = anchors([outputs, *documents])
    artifacts, used, omitted = [], 0, 0
    for document in documents:
        bounded = project(document, terms)
        size = len(encode(bounded))
        if size > 24 * 1024:
            # Preserve node/capability metadata, explicitly omit an oversized payload.
            bounded = {key: value for key, value in bounded.items() if key != "output"}
            bounded["output"] = {"truncated": True, "reason": "artifact_budget"}
            size = len(encode(bounded))
        if used + size > 96 * 1024:
            omitted += 1
            continue
        used += size
        artifacts.append(bounded)
    return artifacts, {"omitted": omitted, "bytes": used, "projected": True}


def browser_launch_acceptance(criteria, graph, evidence):
    """Prove the exact write/read/launch criterion from a single committed tool chain."""
    # An ID alone cannot establish that the criterion only asks for a launch request.
    if not any(
        c.id == "browser_launch" and c.description == "完成写入和回读后发出本地浏览器打开该文件的请求。"
        for c in criteria
    ):
        return None

    write_key = "file.write_text@1.0.0"
    verify_key = "file.verify_html"
    launch_key = "browser.open_local_page@1.0.0"
    capabilities = (write_key, verify_key, launch_key)
    verify_versions = ("file.verify_html@1.0.0", "file.verify_html@1.1.0")
    receipts = {}
    for index, artifact in enumerate(evidence["artifacts"]):
        capability = artifact.get("capability")
        if capability in verify_versions:
            capability = verify_key
        if capability not in capabilities:
            continue
        if capability in receipts or not isinstance(artifact.get("output"), dict):
            return None
        receipts[capability] = (index, artifact)
    if receipts.keys() != set(capabilities):
        return None

    indexed = [receipts[capability] for capability in capabilities]
    write, read, launch = [artifact["output"] for _, artifact in indexed]
    path = write.get("path")
    written = write.get("bytes_written")
    verified = read.get("bytes_verified")
    if (
        not isinstance(path, str) or not path
        or path != read.get("path") or path != launch.get("path")
        or type(written) is not int or written <= 0 or type(verified) is not int or written != verified
        or launch.get("launch_requested") is not True
    ):
        return None

    nodes = {node.id: node for node in graph.nodes}
    chain = [nodes.get(artifact.get("source_node")) for _, artifact in indexed]
    if any(
        node is None or node.kind != "tool" or node.capability.key != artifact["capability"]
        for node, (_, artifact) in zip(chain, indexed, strict=True)
    ):
        return None
    writer, reader, launcher = chain
    if writer.id not in reader.depends_on or reader.id not in launcher.depends_on:
        return None

    return CriterionEvidence(
        criterion_id="browser_launch", verdict="supported",
        evidence=[
            f"/evidence/artifacts/{indexed[0][0]}/output/path",
            f"/evidence/artifacts/{indexed[1][0]}/output/bytes_verified",
            f"/evidence/artifacts/{indexed[2][0]}/output/launch_requested",
        ],
        reason="Committed receipts for the same path prove write, read-back and launch request in that order.",
    )
