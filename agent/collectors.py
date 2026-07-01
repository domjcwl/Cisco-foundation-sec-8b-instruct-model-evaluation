"""
Collectors — read the (stubbed) data sources from disk and assemble per-domain
evidence bundles. In production these would SSH/Netmiko into devices or query
Splunk; here they read static files so the testbed is deterministic.

Output: a dict[str, str] of named evidence blobs, plus structured inventory.
Collectors run in parallel in the LangGraph.
"""
from __future__ import annotations

from pathlib import Path

from .settings import get_settings


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return f"[collector] MISSING FILE: {path}"


def _read_dir(d: Path, pattern: str = "*") -> dict[str, str]:
    out: dict[str, str] = {}
    if not d.exists():
        return {f"_missing_dir": str(d)}
    for p in sorted(d.glob(pattern)):
        if p.is_file():
            out[p.name] = _read(p)
    return out


# ---------------------------------------------------------------------------
# Individual collectors (one per data source). Each returns a labelled blob.
# ---------------------------------------------------------------------------

def collect_configs() -> dict[str, str]:
    s = get_settings()
    return _read_dir(s.path("configs_dir"), "*.cfg")


def collect_syslog() -> dict[str, str]:
    s = get_settings()
    return _read_dir(s.path("syslog_dir"), "*.log")


def collect_topology() -> dict[str, str]:
    s = get_settings()
    return _read_dir(s.path("topology_dir"), "*.txt")


def collect_aaa() -> dict[str, str]:
    s = get_settings()
    return _read_dir(s.path("aaa_dir"), "*.log")


def collect_inventory() -> str:
    s = get_settings()
    return _read(s.path("inventory_file"))


def collect_interface_controlplane() -> dict[str, str]:
    """Interface + control-plane state lives in the topology dir (control_plane.txt,
    spanning_tree.txt). Pulled out as its own collector for the control-plane spec."""
    s = get_settings()
    topo = s.path("topology_dir")
    keys = ["control_plane.txt", "spanning_tree.txt"]
    out: dict[str, str] = {}
    for k in keys:
        out[k] = _read(topo / k)
    return out


# ---------------------------------------------------------------------------
# Aggregate: build the full evidence bundle consumed by specialists.
# ---------------------------------------------------------------------------

def collect_all() -> dict:
    """Run every collector and return a single evidence bundle."""
    bundle = {
        "configs": collect_configs(),
        "syslog": collect_syslog(),
        "topology": collect_topology(),
        "aaa": collect_aaa(),
        "inventory": collect_inventory(),
        "iface_controlplane": collect_interface_controlplane(),
    }
    return bundle


def _join_blobs(blobs: dict[str, str], header: str) -> str:
    """Render a dict of named blobs into a single delimited text block."""
    chunks = [f"##### {header} #####"]
    for name, content in blobs.items():
        chunks.append(f"\n----- {name} -----\n{content.strip()}")
    return "\n".join(chunks)


def evidence_for_domain(bundle: dict, domain: str) -> str:
    """
    Select and format the evidence each specialist should see.
    Specialists get a focused slice (decomposition is where the 8B model wins),
    but always enough cross-domain context to reason about attack paths.
    """
    configs = _join_blobs(bundle["configs"], "RUNNING CONFIGS")
    syslog = _join_blobs(bundle["syslog"], "SYSLOG (12h)")
    topo = _join_blobs(bundle["topology"], "TOPOLOGY / MAC / ARP / CDP / STP")
    aaa = _join_blobs(bundle["aaa"], "AAA / TACACS+ LOGS")
    inv = f"##### DEVICE / SOFTWARE INVENTORY #####\n{bundle['inventory']}"
    ifcp = _join_blobs(bundle["iface_controlplane"], "INTERFACE & CONTROL-PLANE STATE")

    if domain == "config-hardening":
        return "\n\n".join([configs, inv])
    if domain == "l2-switching":
        return "\n\n".join([configs, topo, syslog])
    if domain == "control-plane":
        return "\n\n".join([ifcp, configs, syslog])
    if domain == "identity-aaa":
        return "\n\n".join([aaa, syslog, configs])
    if domain == "vuln-cve-intel":
        return "\n\n".join([inv, configs, ifcp])
    # default: everything
    return "\n\n".join([configs, syslog, topo, aaa, inv, ifcp])
