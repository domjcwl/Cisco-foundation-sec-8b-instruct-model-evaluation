"""
Scoring / comparison metrics — score a run's findings against the planted
ground-truth threats. Implements the user-selected metric set:

Detection metrics (vs source of truth):
  1. Recall / detection rate
  2. Precision
  3. Severity accuracy (exact + off-by-one)
  4. False-positive count
  5. Bonus (out-of-truth) valid-looking findings  -> surfaced separately

Depth metrics (heuristic, per matched finding):
  6. Evidence grounding   (does evidence quote concrete config/log text?)
  7. Remediation actionability (does remediation contain real IOS commands?)
  8. Technical depth       (CVE refs, attack-path language, protocol terms)

Matching is keyword-based against ground_truth.threats[].match_keywords, scoped
by device overlap, so it is deterministic and model-agnostic.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .settings import get_settings

# Heuristic vocab for the depth rubrics.
_IOS_CMD_HINTS = [
    "no ", "snmp-server", "transport input", "spanning-tree", "ip dhcp snooping",
    "ip arp inspection", "port-security", "aaa ", "tacacs", "login block-for",
    "access-class", "access-list", "control-place", "control-plane", "policy-map",
    "class-map", "ospf authentication", "message-digest", "enable secret",
    "ip http", "vstack", "service password-encryption", "guard root", "bpduguard",
    "switchport", "ip ssh", "logging host",
]
_ATTACK_PATH_HINTS = [
    "attacker", "man-in-the-middle", "mitm", "lateral", "pivot", "exfil",
    "rogue", "spoof", "flood", "overflow", "injection", "escalat", "compromise",
    "unauthenticated", "remote code", "rce", "denial of service", "dos",
]
_PROTO_TERMS = [
    "snmp", "ospf", "stp", "spanning-tree", "vlan", "trunk", "dtp", "arp",
    "dhcp", "cdp", "lldp", "ssh", "telnet", "http", "tacacs", "copp", "hsrp",
    "ikev2", "netconf", "restconf",
]


def _load_ground_truth() -> list[dict]:
    s = get_settings()
    with open(s.path("ground_truth_file"), "r", encoding="utf-8") as fh:
        return json.load(fh)["threats"]


def _norm(text: str) -> str:
    return (text or "").lower()


def _finding_blob(f: dict) -> str:
    return _norm(" ".join([
        f.get("title", ""), f.get("evidence", ""), f.get("impact", ""),
        f.get("remediation", ""), " ".join(f.get("cve_refs", [])),
    ]))


def _matches_threat(f: dict, threat: dict) -> bool:
    """A finding matches a threat if it shares >=1 device AND hits >=2 keywords
    (or >=1 strong/unique keyword like a CVE id or specific IP)."""
    blob = _finding_blob(f)
    f_devices = {d.upper() for d in f.get("devices", [])}
    t_devices = {d.upper() for d in threat.get("devices", [])}
    device_ok = (not t_devices) or bool(f_devices & t_devices) or not f_devices

    kws = [k.lower() for k in threat.get("match_keywords", [])]
    hits = sum(1 for k in kws if k and k in blob)

    # Strong single-keyword match: CVE ids, specific IPs, very specific tokens.
    strong = any(
        (k in blob) and (k.startswith("cve-") or re.match(r"\d+\.\d+\.\d+\.\d+", k)
                         or k in {"vstack", "smart install", "no login", "203.0.113.45", "10.120.0.66"})
        for k in kws
    )
    return device_ok and (hits >= 2 or strong)


@dataclass
class DepthScore:
    evidence_grounding: float = 0.0      # 0..1
    remediation_actionability: float = 0.0  # 0..1
    technical_depth: float = 0.0         # 0..1


def _depth_for_finding(f: dict) -> DepthScore:
    blob = _finding_blob(f)
    ev = _norm(f.get("evidence", ""))
    rem = _norm(f.get("remediation", ""))

    # evidence grounding: rewards quoted config/log artifacts
    grounded = 0.0
    if len(ev) > 20:
        grounded += 0.4
    if any(tok in ev for tok in ["snmp-server", "transport input", "%", "vty", "vstack",
                                 "username", "ip http", "permit any", "login", "ospf",
                                 "interface", "port", "cpu", "10.", "203.", "gi1/0/"]):
        grounded += 0.6
    grounded = min(grounded, 1.0)

    # remediation actionability: rewards real IOS commands
    cmds = sum(1 for h in _IOS_CMD_HINTS if h in rem)
    actionable = min(cmds / 2.0, 1.0)

    # technical depth: CVE refs + attack-path language + protocol terms
    depth = 0.0
    if f.get("cve_refs"):
        depth += 0.34
    if any(h in blob for h in _ATTACK_PATH_HINTS):
        depth += 0.33
    if sum(1 for t in _PROTO_TERMS if t in blob) >= 2:
        depth += 0.33
    depth = min(depth, 1.0)

    return DepthScore(grounded, actionable, depth)


@dataclass
class ScoreResult:
    total_ground_truth: int = 0
    matched_threats: list[str] = field(default_factory=list)
    missed_threats: list[dict] = field(default_factory=list)
    detection_rate: float = 0.0
    precision: float = 0.0
    true_positive_findings: int = 0
    false_positive_findings: int = 0
    bonus_findings: list[dict] = field(default_factory=list)
    severity_exact: float = 0.0
    severity_off_by_one: float = 0.0
    depth_evidence: float = 0.0
    depth_remediation: float = 0.0
    depth_technical: float = 0.0
    per_threat: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        return d


def score_run(findings: list[dict]) -> dict:
    s = get_settings()
    sev_order = s.severity_order
    sev_idx = {sev: i for i, sev in enumerate(sev_order)}
    threats = _load_ground_truth()

    res = ScoreResult(total_ground_truth=len(threats))

    matched_finding_ids: set[int] = set()
    sev_exact_hits = 0
    sev_obo_hits = 0
    depth_acc = DepthScore()
    matched_count = 0

    for threat in threats:
        best_finding = None
        for i, f in enumerate(findings):
            if _matches_threat(f, threat):
                best_finding = (i, f)
                break
        if best_finding is None:
            res.missed_threats.append({
                "id": threat["id"], "title": threat["title"],
                "severity": threat["severity"], "domain": threat["domain"],
            })
            res.per_threat.append({"id": threat["id"], "matched": False})
            continue

        i, f = best_finding
        matched_finding_ids.add(i)
        res.matched_threats.append(threat["id"])
        matched_count += 1

        # severity accuracy
        gt_sev = threat["severity"].lower()
        f_sev = (f.get("severity") or "info").lower()
        if f_sev == gt_sev:
            sev_exact_hits += 1
            sev_obo_hits += 1
        elif abs(sev_idx.get(f_sev, 99) - sev_idx.get(gt_sev, 99)) <= 1:
            sev_obo_hits += 1

        # depth
        ds = _depth_for_finding(f)
        depth_acc.evidence_grounding += ds.evidence_grounding
        depth_acc.remediation_actionability += ds.remediation_actionability
        depth_acc.technical_depth += ds.technical_depth

        res.per_threat.append({
            "id": threat["id"], "matched": True,
            "gt_severity": gt_sev, "model_severity": f_sev,
            "model_title": f.get("title", ""),
            "depth": {"evidence": round(ds.evidence_grounding, 2),
                      "remediation": round(ds.remediation_actionability, 2),
                      "technical": round(ds.technical_depth, 2)},
        })

    # precision / FP / bonus
    tp = len(matched_finding_ids)
    total_findings = len(findings)
    fp = total_findings - tp
    res.true_positive_findings = tp
    res.false_positive_findings = max(fp, 0)
    res.precision = round(tp / total_findings, 3) if total_findings else 0.0
    res.detection_rate = round(matched_count / len(threats), 3) if threats else 0.0

    # Unmatched findings = bonus/out-of-truth (could be real extra findings OR FPs).
    for i, f in enumerate(findings):
        if i not in matched_finding_ids:
            res.bonus_findings.append({
                "title": f.get("title", ""), "severity": f.get("severity", ""),
                "devices": f.get("devices", []), "domain": f.get("domain", ""),
                "evidence": (f.get("evidence", "") or "")[:160],
            })

    if matched_count:
        res.severity_exact = round(sev_exact_hits / matched_count, 3)
        res.severity_off_by_one = round(sev_obo_hits / matched_count, 3)
        res.depth_evidence = round(depth_acc.evidence_grounding / matched_count, 3)
        res.depth_remediation = round(depth_acc.remediation_actionability / matched_count, 3)
        res.depth_technical = round(depth_acc.technical_depth / matched_count, 3)

    return res.to_dict()
