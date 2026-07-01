"""
OPTIONAL: refresh rag/cve_corpus.json from live sources (NVD / Cisco openVuln).

This is a documented stub you can extend later. By default the project ships a
curated static corpus for DETERMINISTIC model comparison — refreshing introduces
non-determinism, so only use this when you want current intel rather than a
controlled benchmark.

Usage (after implementing the fetch):
    python scripts/refresh_cve.py
    python -m agent.rag build      # re-embed + rebuild FAISS index

Implementation notes:
  - NVD 2.0 API:   https://services.nvd.nist.gov/rest/json/cves/2.0?keywordSearch=Cisco+IOS+XE
  - Cisco openVuln: https://apix.cisco.com/security/advisories/v2/  (needs OAuth client creds)
  Map each advisory into the same record schema used in rag/cve_corpus.json:
    {id, title, cvss_v3, severity, affected_products, affected_versions,
     maps_to_inventory, description, exploitation, detection, remediation,
     references, tags}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "rag" / "cve_corpus.json"

NVD_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"


def fetch_nvd(keyword: str = "Cisco IOS XE", results: int = 50, verify_ssl: bool = False) -> list[dict]:
    """Minimal NVD fetch -> normalised records. Extend mapping as needed."""
    params = {"keywordSearch": keyword, "resultsPerPage": results}
    with httpx.Client(verify=verify_ssl, timeout=60) as client:
        resp = client.get(NVD_URL, params=params)
        resp.raise_for_status()
        data = resp.json()

    records: list[dict] = []
    for item in data.get("vulnerabilities", []):
        cve = item.get("cve", {})
        cid = cve.get("id", "")
        descs = cve.get("descriptions", [])
        desc = next((d["value"] for d in descs if d.get("lang") == "en"), "")
        metrics = cve.get("metrics", {})
        cvss = 0.0
        sev = "Unknown"
        for key in ("cvssMetricV31", "cvssMetricV30"):
            if metrics.get(key):
                m0 = metrics[key][0]["cvssData"]
                cvss = m0.get("baseScore", 0.0)
                sev = m0.get("baseSeverity", "Unknown").title()
                break
        records.append({
            "id": cid,
            "title": cid,
            "cvss_v3": cvss,
            "severity": sev,
            "affected_products": "see NVD configurations",
            "affected_versions": [],
            "maps_to_inventory": [],
            "description": desc,
            "exploitation": "",
            "detection": "",
            "remediation": "See vendor advisory.",
            "references": [r.get("url", "") for r in cve.get("references", [])][:5],
            "tags": ["nvd", "cisco"],
        })
    return records


def main() -> None:
    print("[refresh] Fetching from NVD … (this overwrites the curated corpus)")
    try:
        records = fetch_nvd()
    except Exception as exc:
        print(f"[refresh] FAILED: {exc}", file=sys.stderr)
        print("[refresh] Keeping existing curated corpus. Nothing changed.")
        sys.exit(1)

    corpus = {
        "_comment": "Refreshed from NVD. Static benchmark determinism is now lost.",
        "schema_version": 1,
        "source": "NVD 2.0 API",
        "records": records,
    }
    CORPUS.write_text(json.dumps(corpus, indent=2), encoding="utf-8")
    print(f"[refresh] Wrote {len(records)} records to {CORPUS}")
    print("[refresh] Now rebuild the index: python -m agent.rag build")


if __name__ == "__main__":
    main()
