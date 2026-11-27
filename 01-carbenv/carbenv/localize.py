"""Turn Adaption-localized meal descriptions into CarbEnv tasks, keeping only those that pass exact checks.

Each localized row is joined to its source row (`translation_join_id`), and the source text to its task.
Kept only if: every number in the source survives (Indic digits normalized to ASCII), no new numbers
appear, the text is in the target script, every amount-setting unit in the source (cup, tablespoon,
teaspoon, slice, g, oz, container, bottle, can, packet) appears in an accepted form for the locale, no
vessel word that changes the amount (katori, bowl, tumbler, glass) appears unless the source has it,
and an LLM faithfulness screen finds the same foods, preparations and units (a filter, never a label).
The gold label and items are the source task's, never Adaption's.
Added after audit 3, which found cup renamed to katori/bowl (hi) and tumbler (ta), and cream sauce
translated as makhani sauce, all passing the number check.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from carbenv.foods import DATA
from carbenv.server.carb_environment import load_tasks

NUMBER = re.compile(r"\d+(?:[./]\d+)?")
SCRIPTS = {"hi-Deva-IN": "DEVANAGARI", "en-Latn-IN": "LATIN",
           # Added 2026-11-27 (PLAN.md, Adaptive Data): seven more Indian languages.
           "bn-Beng-IN": "BENGALI", "te-Telu-IN": "TELUGU", "mr-Deva-IN": "DEVANAGARI", "ml-Mlym-IN": "MALAYALAM",
           "kn-Knda-IN": "KANNADA", "gu-Gujr-IN": "GUJARATI", "pa-Guru-IN": "GURMUKHI"}
LOCALE = {code: code.split("-")[0] for code in SCRIPTS} | {"en-Latn-IN": "enin"}


def ascii_digits(text: str) -> str:
    return "".join(str(unicodedata.digit(ch)) if ch.isdigit() and not ch.isascii() else ch for ch in text)


def numbers(text: str) -> Counter:
    return Counter(NUMBER.findall(ascii_digits(text)))


def in_script(text: str, script: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    return bool(letters) and sum(script in unicodedata.name(ch, "") for ch in letters) / len(letters) >= 0.6


# Accepted renderings of each amount-setting unit, per locale (English forms are always accepted).
# The seven later languages' forms were drafted by hand and then checked against the pilot output (core150).
UNIT_FORMS = {
    "cup": {"hi": ["कप"], "bn": ["কাপ"], "te": ["కప్"], "mr": ["कप"], "ml": ["കപ്പ്"],
            "kn": ["ಕಪ್"], "gu": ["કપ"], "pa": ["ਕੱਪ", "ਕਪ"]},
    "tablespoon": {"hi": ["टेबलस्पून", "बड़ा चम्मच", "बड़े चम्मच"], "bn": ["টেবিল চামচ", "টেবিলচামচ", "টেবিলস্পুন", "টেবিল-চামচ"],
                   "te": ["టేబుల్ స్పూన్", "టేబుల్‌స్పూన్", "టేబుల్స్పూన్", "పెద్ద చెంచా"],
                   "mr": ["टेबलस्पून", "टेबल स्पून", "मोठा चमचा", "मोठे चमचे"],
                   "ml": ["ടേബിൾ സ്പൂൺ", "ടേബിൾസ്പൂൺ", "വലിയ സ്പൂൺ"],
                   "kn": ["ಟೇಬಲ್ ಸ್ಪೂನ್", "ಟೇಬಲ್‌ಸ್ಪೂನ್", "ಟೇಬಲ್ಸ್ಪೂನ್", "ದೊಡ್ಡ ಚಮಚ", "ಟೇಬಲ್ ಚಮಚ"],
                   "gu": ["ટેબલસ્પૂન", "ટેબલ સ્પૂન", "મોટી ચમચી", "મોટા ચમચા"],
                   "pa": ["ਟੇਬਲਸਪੂਨ", "ਟੇਬਲ ਸਪੂਨ", "ਵੱਡਾ ਚਮਚ", "ਵੱਡੇ ਚਮਚ"]},
    "teaspoon": {"hi": ["टीस्पून", "छोटा चम्मच", "छोटे चम्मच"], "bn": ["চা চামচ", "চা-চামচ", "চামচ চা", "টিস্পুন", "টি স্পুন"],
                 "te": ["టీ స్పూన్", "టీస్పూన్", "చిన్న చెంచా"],
                 "mr": ["टीस्पून", "टी स्पून", "छोटा चमचा", "छोटे चमचे", "चहाचा चमचा", "चहाचे चमचे"],
                 "ml": ["ടീസ്പൂൺ", "ടീ സ്പൂൺ", "ചെറിയ സ്പൂൺ"],
                 "kn": ["ಟೀ ಸ್ಪೂನ್", "ಟೀಸ್ಪೂನ್", "ಚಿಕ್ಕ ಚಮಚ", "ಸಣ್ಣ ಚಮಚ"],
                 "gu": ["ટીસ્પૂન", "ટી સ્પૂન", "નાની ચમચી", "ચાની ચમચી"],
                 "pa": ["ਟੀਸਪੂਨ", "ਟੀ ਸਪੂਨ", "ਛੋਟਾ ਚਮਚ", "ਛੋਟੇ ਚਮਚ"]},
    "slice": {"hi": ["स्लाइस", "टुकड़"], "bn": ["স্লাইস", "টুকরো", "টুকরা"],
              "te": ["స్లైస్", "ముక్క"], "mr": ["स्लाइस", "स्लाईस", "काप", "तुकड"], "ml": ["സ്ലൈസ്", "കഷ്ണ", "കഷണ"],
              "kn": ["ಸ್ಲೈಸ್", "ತುಂಡು", "ತುಣುಕು", "ಹೋಳು"], "gu": ["સ્લાઇસ", "સ્લાઈસ", "ટુકડ"], "pa": ["ਸਲਾਈਸ", "ਟੁਕੜ"]},
    "g": {"hi": ["ग्राम"], "bn": ["গ্রাম"], "te": ["గ్రా"], "mr": ["ग्रॅम", "ग्राम"], "ml": ["ഗ്രാം"],
          "kn": ["ಗ್ರಾಂ", "ಗ್ರಾಮ್"], "gu": ["ગ્રામ"], "pa": ["ਗ੍ਰਾਮ", "ਗ੍ਰਾਮ"]},
    "oz": {"hi": ["औंस"], "bn": ["আউন্স"], "te": ["ఔన్స్", "ఔన్సు"], "mr": ["औंस"],
           "ml": ["ഔൺസ്", "ഔൺസ"], "kn": ["ಔನ್ಸ್"], "gu": ["ઔંસ"], "pa": ["ਔਂਸ", "ਔਂਸ"]},
    "container": {"hi": ["कंटेनर", "डिब्बा", "डिब्बे"], "bn": ["কন্টেইনার", "কনটেইনার", "পাত্র"],
                  "te": ["కంటైనర్", "డబ్బా"], "mr": ["कंटेनर", "डबा", "डबे"], "ml": ["കണ്ടെയ്നർ", "പാത്ര"],
                  "kn": ["ಕಂಟೇನರ್", "ಡಬ್ಬ"], "gu": ["કન્ટેનર", "ડબ્બ"], "pa": ["ਕੰਟੇਨਰ", "ਡੱਬ"]},
    "bottle": {"hi": ["बोतल"], "bn": ["বোতল"], "te": ["సీసా", "బాటిల్"], "mr": ["बाटली", "बाटल्या"],
               "ml": ["കുപ്പി", "ബോട്ടിൽ"], "kn": ["ಬಾಟಲ್", "ಬಾಟಲಿ", "ಸೀಸೆ"], "gu": ["બોટલ"], "pa": ["ਬੋਤਲ"]},
    "can": {"hi": ["कैन", "डिब्बा"], "bn": ["ক্যান", "টিন"], "te": ["క్యాన్", "డబ్బా", "టిన్"],
            "mr": ["कॅन", "डबा"], "ml": ["ക്യാൻ", "ടിൻ", "ഡബ്ബ"], "kn": ["ಕ್ಯಾನ್", "ಡಬ್ಬ", "ಟಿನ್"], "gu": ["કેન", "ડબ્બ"],
            "pa": ["ਕੈਨ", "ਡੱਬ"]},
    "packet": {"hi": ["पैकेट"], "bn": ["প্যাকেট"], "te": ["ప్యాకెట్"], "mr": ["पाकीट", "पॅकेट"],
               "ml": ["പാക്കറ്റ്", "പാക്കറ്റ"], "kn": ["ಪ್ಯಾಕೆಟ್"], "gu": ["પેકેટ"], "pa": ["ਪੈਕੇਟ", "ਪੈਕਟ"]},
}
VESSELS = {"hi": ["कटोरी", "कटोरा", "कटोरे", "तसला", "गिलास", "ग्लास"],
           "enin": ["katori", "bowl", "tumbler", "glass"],
           # Bowl, glass and tumbler words; generic container words (Malayalam paathram) are not vessels.
           "bn": ["বাটি", "গ্লাস", "বাউল"], "te": ["గిన్నె", "గ్లాసు", "గ్లాస్", "టంబ్లర్", "లోటా"],
           "mr": ["वाटी", "वाट्या", "ग्लास", "पेला", "पेले"], "ml": ["കിണ്ണം", "ഗ്ലാസ്", "ടംബ്ലർ", "ബൗൾ"],
           "kn": ["ಬಟ್ಟಲು", "ಲೋಟ", "ಗ್ಲಾಸ್"], "gu": ["વાટકી", "વાટકો", "ગ્લાસ", "વાડકો", "વાડકી"],
           "pa": ["ਕਟੋਰੀ", "ਕਟੋਰਾ", "ਗਲਾਸ", "ਕੌਲੀ"]}
SOURCE_VESSEL = re.compile(r"\b(bowl|glass|tumbler)\b", re.I)


def units_in(source: str) -> list[str]:
    """Amount-setting units stated right after a number in the source (e.g. "1 1/2 cup", "180 g")."""
    found = []
    for unit in UNIT_FORMS:
        if re.search(rf"\d\s*(?:\d/\d\s*)?{unit}s?\b", source, re.I):
            found.append(unit)
    return found


def units_kept(source: str, localized: str, code: str) -> bool:
    locale, text = LOCALE[code], localized.lower()
    for unit in units_in(source):
        forms = [unit] + UNIT_FORMS[unit].get(locale, [])
        if not any(form.lower() in text for form in forms):
            return False
    if not SOURCE_VESSEL.search(source) and any(v.lower() in text for v in VESSELS[locale]):
        return False
    return True


# Regional foods a translation may substitute for a Western food (audit, 27 Nov: "ham sandwich on white, with cheese"
# became a paneer sandwich in Hindi). A form in the localized text needs one of the English words in its source.
# Bread is allowed for roti forms because Bengali, Telugu, Kannada and Malayalam use them for bread itself.
REGIONAL_FOODS = [
    (r"paneer", ["पनीर", "ਪਨੀਰ", "পনির", "પનીર", "పనీర్", "ಪನೀರ್", "പനീർ", ]),
    (r"bread|roti|chap+at+i|paratha|naan|phulka|rotisserie", ["रोटी", "चपाती", "पोळी", "फुलका", "ਰੋਟੀ", "ਚਪਾਤੀ", "রুটি", "চাপাতি",
        "રોટલી", "રોટી", "ચપાતી", "రొట్టె", "చపాతీ", "ರೊಟ್ಟಿ", "ಚಪಾತಿ", "ചപ്പാത്തി", "റൊട്ടി", ]),
    (r"lentil|dh?al\b|bean|pea|nut|legume|cinnamon", ["दाल", "डाळ", "ਦਾਲ", "ডাল", "દાળ", "పప్పు", "ಬೇಳೆ", "പരിപ്പ്"]),
    (r"ghee|clarified", ["घी", "तूप", "ਘਿਓ", "ਘੀ", "ঘি", "ઘી", "నెయ్యి", "ತುಪ್ಪ", "നെയ്യ്", ]),
    (r"appam|hopper", ["अप्पम", "അപ്പം", ]),
    (r"idl[iy]", ["इडली", "ইডলি", "ઇડલી", "ਇਡਲੀ", "ఇడ్లీ", "ಇಡ್ಲಿ", "ഇഡ്ഡലി", ]),
    (r"dosai?", ["डोसा", "दोसा", "ধোসা", "ડોસા", "ਡੋਸਾ", "దోస", "ದೋಸೆ", "ദോശ", ]),
    (r"kh?ich[dr]i|kitchari", ["खिचड़ी", "खिचडी", "ਖਿਚੜੀ", "খিচুড়ি", "ખીચડી"]),
]


def food_swapped(source: str, localized: str) -> bool:
    return any(not re.search(licence, source, re.I) and any(form in localized for form in forms)
               for licence, forms in REGIONAL_FOODS)


def check(source: str, localized: str, code: str) -> str:
    if not localized or not isinstance(localized, str):
        return "empty"
    if numbers(localized) != numbers(source):
        return "numbers changed"
    if not in_script(localized, SCRIPTS[code]):
        return "wrong script"
    if not units_kept(source, localized, code):
        return "unit changed"
    if food_swapped(source, localized):
        return "food swapped"
    return "kept"


FAITHFUL_PROMPT = """You check translations of meal logs used to compute carbohydrate. Source (English) and translation below.
Answer only JSON {"faithful": true or false, "issue": "<short reason or empty>"}.
faithful is true only if the translation names the same foods with the same form and preparation (raw/cooked, fried/baked,
whole/skim, diet/regular, sauce type, filling, flavour), the same quantities, and the same units, with no food added or dropped.
Ignore the meal occasion (breakfast, snack, lunch, dinner): it does not change carbohydrate, and some languages use one word for several.
Source: SOURCE
Translation: TRANSLATION"""


def faithful(source: str, localized: str, client, model: str = "deepseek/deepseek-v4.1-flash") -> tuple[bool, str]:
    """LLM faithfulness screen: a filter only (a failed or unparseable check drops the row), never a label."""
    prompt = FAITHFUL_PROMPT.replace("SOURCE", source).replace("TRANSLATION", localized)
    error = "no attempt"
    for _ in range(2):  # one retry; hidden reasoning used to exhaust a small budget and leave no JSON
        try:
            reply = client.chat.completions.create(model=model, temperature=0, max_tokens=1500,
                                                   messages=[{"role": "user", "content": prompt}],
                                                   response_format={"type": "json_object"},
                                                   extra_body={"reasoning": {"enabled": False}})
            content = reply.choices[0].message.content or ""
            verdict = json.loads(content[content.find("{"):content.rfind("}") + 1])
            return bool(verdict.get("faithful")), str(verdict.get("issue", ""))[:200]
        except Exception as exc:  # unparseable or failed twice: drop, never keep unchecked
            error = f"screen error {type(exc).__name__}"
    return False, error


def build(localized_path: str, split: str) -> tuple[dict[str, list[dict]], Counter]:
    rows = [json.loads(line) for line in open(localized_path)]
    originals = {r["translation_join_id"]: r["original_prompt"] for r in rows if r["target_language_code"] == "original"}
    by_text = {}
    for task in load_tasks(split):
        by_text.setdefault(task["description"], task)
    # Only locales present in this file: a later round must never overwrite an earlier round's files.
    out: dict[str, list[dict]] = {r["target_language_code"]: [] for r in rows if r["target_language_code"] != "original"}
    reasons = Counter()
    for row in rows:
        code = row["target_language_code"]
        if code == "original":
            continue
        source_text = originals.get(row["translation_join_id"])
        task = by_text.get(source_text)
        if task is None:
            reasons["no source task"] += 1
            continue
        localized = row.get("enhanced_prompt") or row.get("original_prompt")
        reason = check(source_text, localized, code)
        reasons[reason] += 1
        if reason == "kept":
            out[code].append({**task, "id": f"{task['id']}_{LOCALE[code]}", "description": localized,
                              "source_description": source_text, "locale": code, "localizer": "adaption"})
    return out, reasons


def main() -> None:
    localized_path, split, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
    out, reasons = build(localized_path, split)
    for code, tasks in out.items():
        path = DATA / "tasks" / f"{prefix}_{LOCALE[code]}.jsonl"
        with path.open("w") as f:
            for task in tasks:
                f.write(json.dumps(task, ensure_ascii=False) + "\n")
        print(f"{path.name}: {len(tasks)} tasks")
    print(dict(reasons))


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] != "screen"):
    main()


EXCLUDED = DATA / "tasks" / "excluded_ids.txt"


def screen(prefix: str, rewrite: bool, locales: set[str] | None = None) -> Counter:
    """Re-check localized task files with the unit rules and the faithfulness screen.
    `rewrite=True` (held-out core files): keep only passing tasks. Otherwise (training files, whose
    row order trajectories depend on): append failing ids to excluded_ids.txt instead."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    from openai import OpenAI
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"], timeout=120, max_retries=2)
    reasons, excluded = Counter(), []
    for code, locale in LOCALE.items():
        path = DATA / "tasks" / f"{prefix}_{locale}.jsonl"
        if not path.exists() or (locales and locale not in locales):  # frozen files are never re-screened
            continue
        tasks = [json.loads(line) for line in path.open()]

        def verdict(task):
            reason = check(task["source_description"], task["description"], code)
            if reason != "kept":
                return reason, ""
            ok, issue = faithful(task["source_description"], task["description"], client)
            return ("kept", "") if ok else ("not faithful", issue)

        results = list(ThreadPoolExecutor(16).map(verdict, tasks))
        for task, (reason, issue) in zip(tasks, results):
            reasons[(locale, reason)] += 1
            task["screen"] = {"reason": reason, "issue": issue}
        if rewrite:
            with path.open("w") as f:
                for task in tasks:
                    if task["screen"]["reason"] == "kept":
                        f.write(json.dumps(task, ensure_ascii=False) + "\n")
        else:
            excluded += [t["id"] for t in tasks if t["screen"]["reason"] != "kept"]
        with (DATA / "tasks" / f"{prefix}_{locale}.screen.jsonl").open("w") as f:
            for task in tasks:
                f.write(json.dumps({"id": task["id"], **task["screen"]}, ensure_ascii=False) + "\n")
    if excluded:
        with EXCLUDED.open("a") as f:
            f.write("".join(i + "\n" for i in excluded))
    return reasons


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "screen":
    print(dict(screen(sys.argv[2], rewrite=sys.argv[3] == "rewrite", locales=set(sys.argv[4].split(",")) if len(sys.argv) > 4 else None)))
