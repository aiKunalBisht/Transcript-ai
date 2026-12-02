# speaker_normalizer.py — v3.2
# Speaker Normalization + Role Extraction
#
# v3.1 → v3.2 changes:
#
# N4 FIX: [NAME_N] placeholder merge regression.
#   _same_person() (both imported path and inline fallback) collapsed
#   [NAME_1] and [NAME_2] into the same token set {"name"} via:
#     re.findall(r"[a-zA-Z']+", "[NAME_1]") → ["name"]
#     re.findall(r"[a-zA-Z']+", "[NAME_2]") → ["name"]
#   Both reduced to {"name"} → shorter.issubset(longer) → True → incorrect merge.
#   Fix: added _is_numbered_placeholder() at module level and guard in both
#   the imported wrapper and the inline fallback definition. Two [NAME_N]
#   placeholders are the same person only when their full strings match exactly.
#
# N5 FIX: KeyError: 'talk_time_pct' at the diff-correction step.
#   When total_pct == 0 (speakers with no talk_time_pct key), the rounding
#   loop is skipped. The subsequent lines then used s["talk_time_pct"] (no
#   .get() default), raising KeyError on any speaker missing the key.
#   Two-line fix: changed to .get("talk_time_pct", 0) for the sum and
#   .get("talk_time_pct", 0) + diff for the first-speaker correction.
#
# N6 FIX: extract_all_speakers() fallback regex excluded [NAME_N] labels.
#   The fallback character class [A-Za-z\u3040-\u9FFF] does not match '['.
#   Added \[NAME_\d+\] as a first alternate, mirroring the same fix applied
#   to speaker_pat in action_item_extractor.py and speaker_detector.py.
#   Only affects the ImportError fallback path — the primary detect_speakers()
#   call is unchanged.
#
# v3.1 retained unchanged:
#   N1 FIX: extract_all_speakers() delegates to speaker_detector.detect_speakers()
#   N2 FIX: _best_match() uses _same_person() from speaker_detector
#   N3 FIX: Speaker deduplication uses _same_person() + cross-script map

import re
from utils.speaker_detector import detect_speakers

# ── Role suffix patterns ──────────────────────────────────────────────────────
ROLE_PATTERNS = [
    r"\s*\([^)]*\)",
    r"\s*【[^】]*】",
    r"[\s\-]*(さん|様|くん|ちゃん|先生|部長|課長|社長|専務|常務|係長|主任|San|san)\s*",
]

# ── Kanji↔Romaji name mapping ─────────────────────────────────────────────────
try:
    from japanese_names import ROMAJI_TO_KANJI as _ROMAJI_TO_KANJI_FULL, KANJI_TO_ROMAJI
    KNOWN_NAME_PAIRS = {k: [v, v.capitalize()] for k, v in KANJI_TO_ROMAJI.items()}
except ImportError:
    KNOWN_NAME_PAIRS = {
        "田中": ["tanaka", "Tanaka"],
        "鈴木": ["suzuki", "Suzuki"],
        "山本": ["yamamoto", "Yamamoto"],
        "佐藤": ["sato", "Sato"],
    }
    _ROMAJI_TO_KANJI_FULL = {}

_ROMAJI_TO_KANJI: dict[str, str] = {}
for _kanji, _romaji_list in KNOWN_NAME_PAIRS.items():
    for _r in _romaji_list:
        _ROMAJI_TO_KANJI[_r.lower()] = _kanji

# ── Pure role-only labels ─────────────────────────────────────────────────────
ROLE_ONLY_LABELS = {
    "director", "pm", "manager", "lead", "developer",
    "engineer", "sales", "hr", "cto", "ceo", "coo", "vp",
    "部長", "課長", "係長", "主任", "社長", "専務", "常務",
    "backend", "frontend", "backend dev", "frontend dev",
}

# ── N4 FIX: [NAME_N] placeholder detection ───────────────────────────────────
# PII-masked placeholders produced by pii_masker.py follow the pattern
# [NAME_N] where N is a positive integer. Two placeholders with different N
# represent different people and must NEVER be merged by _same_person().
#
# The token-intersection logic in _same_person() strips brackets and digits via
#   re.findall(r"[a-zA-Z']+", "[NAME_1]") → ["name"]
#   re.findall(r"[a-zA-Z']+", "[NAME_2]") → ["name"]
# Both reduce to {"name"} → subset check returns True → incorrect merge.
#
# This guard is applied in BOTH the imported _same_person wrapper and the
# inline fallback definition inside unify_speakers_in_result().
# DSA: O(1) — single regex match.
_NUMBERED_PLACEHOLDER_RE = re.compile(r"^\[NAME_\d+\]$")


def _is_numbered_placeholder(s: str) -> bool:
    """Return True for PII-masked speaker labels like [NAME_1], [NAME_2]."""
    return bool(_NUMBERED_PLACEHOLDER_RE.match(s.strip()))


def normalize_speaker_name(raw: str) -> str:
    """
    Strips role suffixes and normalizes a speaker label to the bare name.

    "Tanaka (Director)" → "Tanaka"
    "田中部長"           → "田中"
    "Sato-san"           → "Sato"
    "[NAME_1]"           → "[NAME_1]"  (placeholder preserved unchanged)
    "(PM)"               → ""  (role-only → empty)
    """
    name = raw.strip()

    # Pass [NAME_N] placeholders through unchanged — role patterns would corrupt them
    if _is_numbered_placeholder(name):
        return name

    # Strip orphaned trailing ) with no opening (
    if name.endswith(")") and "(" not in name:
        name = name[:-1].strip()

    # Strip opening ( with no closing
    if name.startswith("(") and ")" not in name:
        name = name[1:].strip()

    for pattern in ROLE_PATTERNS:
        name = re.sub(pattern, "", name, flags=re.IGNORECASE)
    name = name.strip()

    if name.lower() in ROLE_ONLY_LABELS:
        return name

    return name


def extract_all_speakers(transcript: str) -> dict:
    """
    Returns {normalized_name: raw_label} for every speaker found in the transcript.

    N1 FIX (v3.1): delegates to speaker_detector.detect_speakers() for robust
    multi-format extraction. Falls back to a minimal local regex on ImportError.

    N6 FIX (v3.2): fallback regex now accepts [NAME_N] PII placeholders.
    The original character class [A-Za-z\u3040-\u9FFF] excluded '[', silently
    dropping all masked speakers in the fallback path.
    """
    try:
        from utils.speaker_detector import detect_speakers
        result = detect_speakers(transcript)
        return {name: name for name in result["names"]}
    except ImportError:
        pass

    # N6 FIX: added \[NAME_\d+\] as first alternate so masked speakers are found.
    # Timestamp-colon guard (?!\d{2}) retained from N1 FIX in v3.1.
    fallback_pattern = re.compile(
        r"(?:\[\d{2}:\d{2}(?::\d{2})?\]\s*)?"
        r"(\[NAME_\d+\]|[A-Za-z\u3040-\u9FFF][^\n:：\[\]]{0,40}?)"
        r"\s*[:：](?!\d{2})",
        re.MULTILINE,
    )
    speakers: dict[str, str] = {}
    for m in fallback_pattern.finditer(transcript):
        raw = m.group(1).strip()
        if re.match(r"^[0-9]+$", raw):
            continue
        normalized = normalize_speaker_name(raw)
        if normalized and len(normalized) >= 2:
            speakers[normalized] = raw
    return speakers


def unify_speakers_in_result(result: dict, transcript: str) -> dict:
    """
    Unifies speaker names across all result fields after LLM analysis.

    N4 FIX (v3.2): [NAME_N] placeholders are now guarded in _same_person before
    token-intersection runs. [NAME_1] and [NAME_2] are NEVER merged.

    N5 FIX (v3.2): talk_time_pct KeyError is eliminated at the diff-correction
    step. The sum and the first-speaker write both use .get() with 0 default.
    """
    known_speakers = extract_all_speakers(transcript)
    normalized_names = set(known_speakers.keys())

    # ── N4 FIX: load and wrap _same_person with [NAME_N] guard ───────────────
    # Applied to BOTH the imported path and the inline fallback so the guard
    # is active regardless of whether speaker_detector is installed.
    try:
        from utils.speaker_detector import _same_person as _sp_imported

        def _same_person(a: str, b: str) -> bool:
            # N4 FIX: placeholders must match exactly — token intersection
            # strips digits so [NAME_1] and [NAME_2] both become {"name"}.
            if _is_numbered_placeholder(a) or _is_numbered_placeholder(b):
                return a.strip() == b.strip()
            return _sp_imported(a, b)

    except ImportError:
        # Inline fallback: token-intersection with 3-char guard
        def _same_person(a: str, b: str) -> bool:
            if a.lower().strip() == b.lower().strip():
                return True
            # N4 FIX: guard before token extraction — both [NAME_1] and
            # [NAME_2] reduce to {"name"} which would incorrectly match.
            if _is_numbered_placeholder(a) or _is_numbered_placeholder(b):
                return False
            ta = set(t for t in re.findall(r"[a-zA-Z']+", a.lower())
                     if t not in {"mr", "ms", "dr", "san", "kun"})
            tb = set(t for t in re.findall(r"[a-zA-Z']+", b.lower())
                     if t not in {"mr", "ms", "dr", "san", "kun"})
            if not ta or not tb:
                return False
            shorter, longer = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
            if len(shorter) == 1:
                tok = next(iter(shorter))
                return tok in longer and len(tok) >= 3
            return shorter.issubset(longer)

    def _best_match(name: str) -> str:
        """
        Find the best normalized transcript speaker for an LLM-returned name.

        Priority:
        1. Direct match (exact string)
        2. Case-insensitive match
        3. Kanji↔Romaji cross-script (田中 ↔ Tanaka)
        4. _same_person() token match  ← N4 FIX: now guards [NAME_N] correctly
        5. Return as-is (no match found)
        """
        n = normalize_speaker_name(name)

        # 1. Direct
        if n in normalized_names:
            return n

        # 2. Case-insensitive
        for known in normalized_names:
            if known.lower() == n.lower():
                return known

        # 3. Kanji↔Romaji cross-script
        if n.lower() in _ROMAJI_TO_KANJI:
            kanji = _ROMAJI_TO_KANJI[n.lower()]
            if kanji in normalized_names:
                return kanji

        for known in normalized_names:
            romaji_versions = KNOWN_NAME_PAIRS.get(known, [])
            if n in romaji_versions or n.lower() in [r.lower() for r in romaji_versions]:
                return known

        # 4. N2 FIX (v3.1) + N4 FIX (v3.2): _same_person() with placeholder guard
        for known in normalized_names:
            if _same_person(n, known):
                return known

        return n

    # Normalize all speaker fields
    for entry in result.get("sentiment", []):
        entry["speaker"] = _best_match(entry.get("speaker", ""))

    for entry in result.get("speakers", []):
        entry["name"] = _best_match(entry.get("name", ""))

    for item in result.get("action_items", []):
        raw_owner = item.get("owner", "")
        if raw_owner and raw_owner.lower() not in ("tbd", "both", "all", "team"):
            item["owner"] = _best_match(raw_owner)

    # ── N3 FIX (v3.1): deduplicate via _same_person_ext ─────────────────────
    # N4 FIX (v3.2): _same_person() called here now guards [NAME_N], so
    # _same_person_ext inherits the fix automatically via the closure.
    def _same_person_ext(a: str, b: str) -> bool:
        if _same_person(a, b):
            return True
        if a.lower() in _ROMAJI_TO_KANJI and _ROMAJI_TO_KANJI[a.lower()] == b:
            return True
        if b.lower() in _ROMAJI_TO_KANJI and _ROMAJI_TO_KANJI[b.lower()] == a:
            return True
        return False

    speakers = result.get("speakers", [])
    deduped: list[dict] = []

    for spk in speakers:
        matched = next(
            (d for d in deduped if _same_person_ext(d["name"], spk["name"])),
            None,
        )
        if matched:
            matched["talk_time_pct"] = (
                matched.get("talk_time_pct", 0) + spk.get("talk_time_pct", 0)
            )
        else:
            deduped.append(spk)

    # Clamp talk_time_pct to 100 after merges
    total_pct = sum(s.get("talk_time_pct", 0) for s in deduped)
    if total_pct > 0 and total_pct != 100:
        for s in deduped:
            s["talk_time_pct"] = round(s.get("talk_time_pct", 0) * 100 / total_pct)

    # N5 FIX (v3.2): use .get() — KeyError when total_pct == 0 and rounding
    # loop was skipped, leaving talk_time_pct absent from some speaker dicts.
    if deduped:
        diff = 100 - sum(s.get("talk_time_pct", 0) for s in deduped)
        if diff:
            deduped[0]["talk_time_pct"] = deduped[0].get("talk_time_pct", 0) + diff

    result["speakers"] = deduped
    return result


# ── ROLE / SENIORITY HINTS ────────────────────────────────────────────────────
_SENIORITY_RANK_JA = {
    "社長": 8, "代表": 8, "専務": 7, "常務": 6,
    "部長": 5, "課長": 4, "係長": 3, "主任": 2,
}

_SENIORITY_RANK_EN = {
    "ceo": 8, "president": 8, "coo": 7, "cto": 7,
    "vp": 6, "director": 5, "head": 5,
    "manager": 4, "senior": 3, "lead": 2, "pm": 2,
}


def extract_role_hint(raw_label: str) -> dict:
    """
    Pulls seniority-relevant role from ONE raw speaker label without modifying name.
    Returns {"role": str, "rank": int}. rank=0 means unknown, not junior.
    """
    raw  = raw_label.strip()
    role = ""
    rank = 0

    paren      = re.search(r"[\(（【]([^\)）】]*)[\)）】]", raw)
    paren_text = paren.group(1).strip() if paren else ""

    for text, is_paren in ((paren_text, True), (raw, False)):
        if not text:
            continue
        low = text.lower()
        for word, r in _SENIORITY_RANK_JA.items():
            if word in text and r > rank:
                role, rank = (text if is_paren else word), r
        for word, r in _SENIORITY_RANK_EN.items():
            if re.search(rf"\b{re.escape(word)}\b", low) and r > rank:
                role, rank = (text if is_paren else word), r

    return {"role": role, "rank": rank}


def extract_role_hints(transcript: str) -> dict:
    """Returns {normalized_name: {"role": str, "rank": int}} for all speakers."""
    return {name: extract_role_hint(raw)
            for name, raw in extract_all_speakers(transcript).items()}


# ── Self-test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    print("=== speaker_normalizer v3.2 — Self-Tests ===\n")
    all_pass = True

    # ── N4 FIX: [NAME_N] must NOT merge ──────────────────────────────────────
    print("--- N4 FIX: [NAME_N] placeholder deduplication ---")
    result_masked = {
        "sentiment": [
            {"speaker": "[NAME_1]", "score": "neutral"},
            {"speaker": "[NAME_2]", "score": "positive"},
            {"speaker": "[NAME_3]", "score": "negative"},
        ],
        "speakers": [
            {"name": "[NAME_1]", "talk_time_pct": 40},
            {"name": "[NAME_2]", "talk_time_pct": 35},
            {"name": "[NAME_3]", "talk_time_pct": 25},
        ],
        "action_items": [
            {"task": "Send revised proposal", "owner": "[NAME_3]", "deadline": "Friday"},
        ],
    }
    masked_transcript = (
        "[NAME_1]: ご提案いただいた内容、拝見いたしました。品質面については評価しております。\n"
        "[NAME_2]: Thank you. We're committed to meeting your Q1 delivery requirements.\n"
        "[NAME_1]: 予算の部分が、少々難しい状況でございます。\n"
        "[NAME_3]: I'll send the revised proposal by Friday.\n"
    )

    fixed_masked = unify_speakers_in_result(result_masked, masked_transcript)
    speaker_names = [s["name"] for s in fixed_masked["speakers"]]
    n4_ok = len(speaker_names) == 3
    sym = "✓" if n4_ok else "✗"
    print(f"  {sym}  [NAME_1], [NAME_2], [NAME_3] kept as 3 separate speakers")
    if not n4_ok:
        print(f"       FAIL: got {len(speaker_names)} speakers — {speaker_names}")
        all_pass = False
    else:
        for s in fixed_masked["speakers"]:
            print(f"       {s['name']:<20} talk_time={s.get('talk_time_pct', '?')}%")

    total = sum(s.get("talk_time_pct", 0) for s in fixed_masked["speakers"])
    pct_ok = total == 100
    sym = "✓" if pct_ok else "✗"
    print(f"  {sym}  talk_time_pct sums to 100 (got {total})")
    if not pct_ok:
        all_pass = False
    print()

    # ── N5 FIX: talk_time_pct KeyError ───────────────────────────────────────
    print("--- N5 FIX: talk_time_pct missing key (total_pct == 0) ---")
    result_no_pct = {
        "sentiment": [],
        "speakers": [
            {"name": "Kumar"},    # no talk_time_pct key
            {"name": "Sharma"},   # no talk_time_pct key
        ],
        "action_items": [],
    }
    transcript_no_pct = "Kumar: I'll follow up.\nSharma: Sounds good.\n"
    try:
        fixed_no_pct = unify_speakers_in_result(result_no_pct, transcript_no_pct)
        print("  ✓  No KeyError when talk_time_pct is missing")
    except KeyError as e:
        print(f"  ✗  KeyError raised: {e}")
        all_pass = False
    print()

    # ── N3 FIX (v3.1 retained): cross-script merge ───────────────────────────
    print("--- N3 FIX: 田中 + Tanaka cross-script merge ---")
    transcript_cs = (
        "Kunal (Lead Engineer): Good morning everyone.\n"
        "Tanaka (Director): ありがとうございます。\n"
        "Sato (PM): We have reviewed the proposal.\n"
        "田中: セキュリティについて確認させてください。\n"
        "Tanaka: I will follow up on that.\n"
    )
    result_cs = {
        "sentiment": [
            {"speaker": "Tanaka (Director)", "score": "neutral"},
            {"speaker": "田中",               "score": "neutral"},
            {"speaker": "Sato",               "score": "positive"},
        ],
        "speakers": [
            {"name": "Tanaka",  "talk_time_pct": 30},
            {"name": "田中",    "talk_time_pct": 20},
            {"name": "Kunal",   "talk_time_pct": 30},
            {"name": "Sato",    "talk_time_pct": 20},
        ],
        "action_items": [
            {"task": "Review proposal", "owner": "Tanaka (Director)", "deadline": "Friday"},
        ],
    }
    fixed_cs = unify_speakers_in_result(result_cs, transcript_cs)
    tanaka_count = sum(
        1 for s in fixed_cs["speakers"]
        if "tanaka" in s["name"].lower() or "田中" in s["name"]
    )
    n3_ok = tanaka_count == 1
    sym = "✓" if n3_ok else "✗"
    print(f"  {sym}  田中 + Tanaka merged into 1 entry (got {tanaka_count})")
    if not n3_ok:
        all_pass = False
    total_cs = sum(s.get("talk_time_pct", 0) for s in fixed_cs["speakers"])
    pct_cs_ok = total_cs == 100
    sym = "✓" if pct_cs_ok else "✗"
    print(f"  {sym}  talk_time_pct sums to 100 after cross-script merge (got {total_cs})")
    if not pct_cs_ok:
        all_pass = False
    print()

    # ── N6 FIX: fallback regex handles [NAME_N] ───────────────────────────────
    print("--- N6 FIX: normalize_speaker_name preserves [NAME_N] ---")
    for placeholder in ["[NAME_1]", "[NAME_2]", "[NAME_10]"]:
        result_norm = normalize_speaker_name(placeholder)
        ok = result_norm == placeholder
        sym = "✓" if ok else "✗"
        print(f"  {sym}  normalize_speaker_name('{placeholder}') → '{result_norm}'")
        if not ok:
            all_pass = False
    print()

    print(f"Result: {'ALL PASS ✓' if all_pass else 'FAILURES ✗'}")