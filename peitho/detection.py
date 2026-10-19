import re
import unicodedata
from dataclasses import dataclass
from itertools import pairwise

from .citations import cite
from .tags import folded_text

DETECTOR_VERSION = 1
TIERS = ("organic_mention", "possible_commercial", "disclosed")
CLAUSE = re.compile(r"(?<=[.!?;,])\s+|\n+")
URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
DISCLOSURE = re.compile(
    r"(?<!\w)(?:paid partnership|paid promotion|sponsored by|sponsored post|"
    r"parceria paga|publicidade paga|conteudo patrocinad[oa]|patrocinad[oa] por)(?!\w)"
    r"|(?<![\w/#@])#(?:ad|sponsored|publi|publicidade|publicidad|anzeige|werbung|anuncio|publicite)(?!\w)"
)
COMMERCIAL = re.compile(
    r"(?<!\w)(?:discount code|promo code|coupon code|affiliate link|affiliate commission|"
    r"gifted by|gifted|sent me (?:this|a|the)|link in bio|collab with|"
    r"cupom(?: de desconto)?|codigo promocional|link de afiliad[oa]|"
    r"recebido de|presente (?:da|do|de)|link na bio|colab com)(?!\w)"
)
AFFILIATE = re.compile(r"[?&](?:affiliate|aff_id|affiliate_id|referral)=[^&\s]+")
BRAND_CONTEXT = {"gifted", "link in bio", "link na bio", "collab with", "colab com"}
NEGATION = re.compile(
    r"(?:\b(?:not|never|no|isn['’]t|wasn['’]t|nao|sem)\b|"
    r"\b(?:what does|o que significa|example of|exemplo de)\b)"
    r"(?:[\s:\"'“”]+[\w'-]+){0,3}[\s:\"'“”]*$"
)


def normalized(value):
    return " ".join(re.findall(r"[^\W_]+", folded_text(value)[0]))


def alias_pattern(value):
    """Match a brand name with its spacing and punctuation variants."""
    parts = re.split(r"([\W_]+)", folded_text(value)[0])
    words = [(i, word) for i, word in enumerate(parts) if i % 2 == 0 and word]
    pattern = re.escape(words[0][1])
    for (i, before), (j, word) in pairwise(words):
        gap = "".join(parts[i + 1 : j])
        if re.fullmatch(r"[\s_-]+", gap):
            joiner = r"[\s_-]+"
        else:
            # Initialisms such as e.l.f. need their punctuation, so "elf" stays a word.
            minimum = 1 if len(before) == len(word) == 1 else 0
            joiner = rf"[\s_.'’‘&+!·-]{{{minimum},3}}"
        pattern += joiner + re.escape(word)
    return pattern


@dataclass(frozen=True)
class Detector:
    brands: dict
    aliases: re.Pattern

    @classmethod
    def compile(cls, config):
        brands = {}
        forms = []
        for i, (role, brand) in enumerate(
            [
                ("brand", config["brand"]),
                *(("competitor", value) for value in config["competitors"]),
            ]
        ):
            key = normalized(brand["name"])
            group = f"brand{i}"
            brands[group] = {"key": key, "role": role, "name": brand["name"]}
            for size, alias in sorted(
                {
                    (len(normalized(value)), alias_pattern(value))
                    for value in (brand["name"], *brand["aliases"])
                }
            ):
                forms.append(
                    (
                        size,
                        f"(?P<{group}_n{len(forms)}>(?<![\\w@#]){alias}(?!\\w))",
                    )
                )
            for value in brand["handles"]:
                handle = re.escape(value.removeprefix("@").lower())
                forms.append(
                    (
                        len(value) + 1,
                        f"(?P<{group}_h{len(forms)}>(?<![\\w./@])@{handle}(?![\\w]|\\.[\\w.]))",
                    )
                )
        return cls(
            brands,
            re.compile("|".join(form for _, form in sorted(forms, reverse=True))),
        )

    def scan(self, passages):
        findings = {}
        for row in passages:
            text = row["text"]
            # Punctuation inside a brand name ("Dr. Jart") does not end a clause.
            folded, origin = folded_text(text)
            names_at = [
                (origin[item.start()], origin[item.end() - 1] + 1)
                for item in self.aliases.finditer(folded)
            ]
            spans = [
                0,
                *(
                    item.end()
                    for item in CLAUSE.finditer(text)
                    if not any(
                        left < item.start() and item.end() < right
                        for left, right in names_at
                    )
                ),
                len(text),
            ]
            for start, end in pairwise(spans):
                clause, positions = folded_text(text[start:end])
                masked = URL.sub(lambda item: " " * len(item[0]), clause)
                names = {}
                for item in self.aliases.finditer(masked):
                    key = item.lastgroup.split("_", 1)[0]
                    names.setdefault(key, item)
                markers = [
                    (2, item)
                    for item in DISCLOSURE.finditer(masked)
                    if not NEGATION.search(
                        masked[max(0, item.start() - 56) : item.start()]
                    )
                ]
                markers.extend(
                    (1, item)
                    for item in COMMERCIAL.finditer(masked)
                    if not NEGATION.search(
                        masked[max(0, item.start() - 56) : item.start()]
                    )
                    and (len(names) == 1 or item[0] not in BRAND_CONTEXT)
                )
                markers.extend(
                    (1, item)
                    for url in URL.finditer(clause)
                    for item in AFFILIATE.finditer(clause, url.start(), url.end())
                )
                if (
                    not markers
                    and row["source_kind"] == "disclosure"
                    and clause.strip()
                ):
                    markers.append((2, re.search(r"\S(?:.*\S)?", clause)))
                if markers:
                    tier, signal = max(markers, key=lambda pair: pair[0])
                    if len(names) == 1:
                        group, match = next(iter(names.items()))
                        left, right = (
                            min(match.start(), signal.start()),
                            max(match.end(), signal.end()),
                        )
                        if right - left <= 320:
                            self.record(
                                findings,
                                self.brands[group],
                                tier,
                                row,
                                clause,
                                positions,
                                start,
                                left,
                                right,
                                signal[0],
                            )
                            continue
                    # A disclosure may be real while the named sponsor remains ambiguous.
                    self.record(
                        findings,
                        {"key": "", "name": None, "role": "unassigned"},
                        tier,
                        row,
                        clause,
                        positions,
                        start,
                        signal.start(),
                        signal.end(),
                        signal[0],
                    )
                for group, item in names.items():
                    self.record(
                        findings,
                        self.brands[group],
                        0,
                        row,
                        clause,
                        positions,
                        start,
                        item.start(),
                        item.end(),
                        None,
                    )
        return findings

    @staticmethod
    def record(
        findings, brand, tier, row, clause, positions, offset, left, right, signal
    ):
        entry = findings.get(brand["key"])
        if entry is None or tier > TIERS.index(entry["tier"]):
            entry = {
                "brand": brand,
                "tier": TIERS[tier],
                "evidence": [],
                "detector_version": DETECTOR_VERSION,
            }
            findings[brand["key"]] = entry
        if entry["tier"] != TIERS[tier] or len(entry["evidence"]) >= 2:
            return
        # Keep surrounding qualifiers while bounding the materialized review quote.
        left = max(0, left - 90)
        right = min(len(clause), right + 90, left + 520)
        start = offset + positions[left]
        end = offset + positions[right - 1] + 1
        while end < len(row["text"]) and unicodedata.combining(row["text"][end]):
            end += 1
        citation = cite(row, start, end)
        if all(
            (item["evidence_id"], item["start_char"], item["end_char"])
            != (citation["evidence_id"], start, end)
            for item in entry["evidence"]
        ):
            entry["evidence"].append({**citation, "signal": signal})
