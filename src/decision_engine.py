from typing import Dict, List

PRIORITY = {"contraindicated": 3, "avoid": 2, "caution": 1, "no_info": 0}

def decide(user: Dict, sentences: List[Dict]) -> Dict:
    status = user.get("status")
    tri = user.get("trimester")

    sorted_hits = sorted(
        sentences,
        key=lambda x: (PRIORITY.get(x["label"], 0), x.get("strength", 0)),
        reverse=True,
    )

    decision = "no_info"
    reasons = []

    if status == "not_pregnant" or status is None:
        return {
            "decision": "no_decision",
            "reasons": [],
            "disclaimer": "Kullanıcı hamile değil veya durum belirsiz. Lütfen hamilelik durumu ve trimester bilgisini belirtin."
        }

    if status == "trying_to_conceive":
        for s in sorted_hits:
            if s.get("for_trying") or s["label"] in {"contraindicated", "avoid"}:
                decision = s["label"]
                reasons.append(s)
                break

    if status == "pregnant":
        for s in sorted_hits:
            if s["label"] in {"contraindicated", "avoid"} and s.get("trimester") and tri and s["trimester"] == tri:
                decision = s["label"]
                reasons.append(s)
                break
        if decision == "no_info":
            for s in sorted_hits:
                if s["label"] in {"contraindicated", "avoid"} and (s.get("trimester") is None):
                    decision = s["label"]
                    reasons.append(s)
                    break
        if decision == "no_info":
            for s in sorted_hits:
                if s["label"] == "caution":
                    decision = "caution"
                    reasons.append(s)
                    break

    if decision == "no_info" and sorted_hits:
        decision = sorted_hits[0]["label"]
        reasons.append(sorted_hits[0])

    reasons = reasons[:3]

    return {
        "decision": decision,
        "reasons": reasons,
        "disclaimer": "Bu bir klinik karar destek prototipidir; tıbbi tavsiye değildir. Lütfen hekiminize danışın."
    }
