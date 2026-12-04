def organ(features):
    a = features.get("anchor_q_overlap", 0)
    d = features.get("depth", 0)
    ds = features.get("domain_seen", 0)
    al = features.get("anchor_len", 0)
    lp = features.get("looks_primary", 0)
    w = features.get("wiki", 0)
    return float(a * 2.0 + w * 1.5 + lp * 1.2 - d * 0.5 - ds * 0.3 - al * 0.1)
