import re
from dataclasses import dataclass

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
            for value in sorted(
                {
                    normalized(brand["name"]),
                    *(normalized(alias) for alias in brand["aliases"]),
                }
            ):
                alias = r"[\s_-]+".join(map(re.escape, value.split()))
                forms.append(
                    (
                        len(value),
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
