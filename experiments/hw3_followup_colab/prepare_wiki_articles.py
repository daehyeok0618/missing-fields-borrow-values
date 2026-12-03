"""Prepare reviewable W2 triples from English Wikipedia snapshots."""

import argparse
import csv
import itertools
import json
import random
import re
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


# Ordered candidate list fixed before any model generation. Only the article data
# and prespecified filters determine which candidates make the draft.
TITLES = {
    "optics": "Canon Inc.|Nikon|Olympus Corporation|FUJIFILM Holdings|Ricoh|Seiko Epson|Brother Industries|Casio|Sharp Corporation|Panasonic|Sony Group|Leica Camera|Hasselblad|Phase One (company)|Blackmagic Design|GoPro|Tamron|Sigma Corporation|Carl Zeiss AG|Konica Minolta",
    "cars": "Toyota|Honda|Nissan|Mazda|Subaru Corporation|Mitsubishi Motors|Suzuki|Ford Motor Company|General Motors|Tesla, Inc.|Hyundai Motor Company|Kia|BMW|Volkswagen|Renault|Volvo Cars|Porsche|Aston Martin|Ferrari|Isuzu",
    "software": "Microsoft|Oracle Corporation|Adobe Inc.|Salesforce|ServiceNow|SAP|Autodesk|Atlassian|Workday, Inc.|Snowflake Inc.|Intuit|HubSpot|DocuSign|Dropbox|Box, Inc.|Palantir Technologies|UiPath|Twilio|Red Hat|GitLab",
    "hardware": "Intel|Advanced Micro Devices|Nvidia|Dell Technologies|HP Inc.|Lenovo|Acer Inc.|Asus|Logitech|IBM|Cisco|Qualcomm|Marvell Technology|Supermicro|Arista Networks|Seagate Technology|Western Digital|Kingston Technology|Corsair Gaming|Razer Inc.",
    "sports": "Nike, Inc.|Adidas|Puma (brand)|ASICS|Skechers|Under Armour|New Balance|Brooks Sports|Saucony|Mizuno|Fila|Vans|Patagonia, Inc.|Columbia Sportswear|The North Face|Timberland (company)|Deckers Brands|Lululemon Athletica|Canada Goose (clothing)|Amer Sports",
    "retail": "Walmart|Target Corporation|Best Buy|Costco|Kroger|Aldi|Lidl|Tesco|Carrefour|7-Eleven|Dollar General|Dollar Tree|The Home Depot|Lowe's|IKEA|Wayfair|Williams-Sonoma, Inc.|Ahold Delhaize|Whole Foods Market|Trader Joe's",
    "restaurant": "McDonald's|Burger King|Wendy's|Starbucks|Domino's|Pizza Hut|KFC|Taco Bell|Chick-fil-A|Chipotle Mexican Grill|Shake Shack|Five Guys|In-N-Out Burger|Panda Express|Subway (restaurant)|Dunkin' Donuts|Tim Hortons|Jollibee|Little Caesars|Papa Johns",
    "industry": "Bosch (company)|Siemens|Schneider Electric|ABB|Eaton Corporation|Emerson Electric|Rockwell Automation|Honeywell|Caterpillar Inc.|Deere & Company|Komatsu Limited|Kubota|CNH Industrial|AGCO|Liebherr|Hitachi|Toshiba|LG Electronics|Daikin|Yaskawa Electric",
}
RESTAURANT_EXTRA = "Dairy Queen|Baskin-Robbins|Carl's Jr.|Jack in the Box|Sonic Drive-In|A&W Restaurants|White Castle (restaurant)|Wingstop|Raising Cane's Chicken Fingers|Chili's|IHOP|Applebee's|Denny's|Bojangles (restaurant)|Cracker Barrel|LongHorn Steakhouse"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
YEAR = re.compile(r"(?<!\d)(?:17|18|19|20)\d{2}(?!\d)")
TIMELINE = re.compile(
    r"\b(?:found(?:ed|ers?|ing|ations?)|establish(?:ed|ments?)|"
    r"incorporat(?:ed|ion)|launch(?:ed|es)?|form(?:ed|ation)|"
    r"origin(?:ated|ally|s)?|traces? (?:its|their) roots|roots date|"
    r"began|started|first opened|opened (?:its|in)|century|"
    r"years? (?:old|ago)|(?:and|of) age|"
    r"merged|merger|predecessor|successor|when (?:it|the company))\b",
    re.I,
)
INFBOX = re.compile(
    r"(?ims)^\s*\|\s*(?:foundation|founded|established)\s*=\s*(.*?)(?=^\s*\|\s*[\w -]+\s*=|^\s*}})"
)
ROLE_NAMES = ("target", "donor1", "donor2")


def fetch(group, titles, directory):
    params = urlencode({
        "action": "query", "format": "json", "formatversion": "2", "redirects": "1",
        "prop": "extracts|revisions|pageprops", "exintro": "1", "explaintext": "1",
        "exlimit": "20", "rvprop": "ids|content|timestamp", "rvslots": "main", "titles": titles,
    })
    request = Request(f"https://en.wikipedia.org/w/api.php?{params}",
                      headers={"User-Agent": "CSE4057W2CourseProject/1.0 (English Wikipedia article data)"})
    with urlopen(request, timeout=30) as response:
        path = directory / f"hw3_w2_{group}.json"
        path.write_bytes(response.read())
    return path


def cleaned_infobox(text):
    match = INFBOX.search(text)
    if match is None:
        return ""
    field = re.sub(r"<!--.*?-->|<ref\b[^>]*?/>|<ref\b[^>]*>.*?</ref>", "", match[1], flags=re.S | re.I)
    return " ".join(field.split())


def lead_sentences(extract):
    parts = []
    for paragraph in extract.splitlines():
        clean = " ".join(re.sub(r"\s*\(\s*\)", "", paragraph).split())
        # Preserve the spacing and words of the returned lead. These placeholders
        # prevent common points inside abbreviations from becoming boundaries.
        fixed = re.sub(r"\b(?:[A-Z]\.){2,}", lambda m: m[0].replace(".", "\u2024"), clean)
        fixed = re.sub(r"\b(?:Inc|Ltd|Co|Corp|Dr|Mr|Mrs|St)\.(?=\s+\S)",
                       lambda m: m[0].replace(".", "\u2024"), fixed)
        parts.extend(s.replace("\u2024", ".") for s in re.split(r"(?<=[.!?])\s+(?=[A-Z“‘])", fixed))
    return parts


def candidate(page):
    if "revisions" not in page or "extract" not in page:
        return None
    rev = page["revisions"][0]
    infobox = cleaned_infobox(rev["slots"]["main"]["content"])
    years = set(YEAR.findall(infobox))
    if len(years) != 1:
        return None
    year = years.pop()
    sentences = lead_sentences(page["extract"])
    retained = []
    for sentence in sentences:
        if (len(sentence.split()) < 12 or len(sentence.split()) > 90 or not sentence.endswith((".", "!", "?"))
                or YEAR.search(sentence) or TIMELINE.search(sentence) or re.search(r"\(\s*;|;\s*\)", sentence)):
            continue
        if retained and len((" ".join(retained) + " " + sentence).split()) > 90:
            break
        retained.append(sentence)
        if len(retained) == 2:
            break
    if not retained:
        return None
    title = page["title"]
    name = re.sub(r"\s+\([^)]*\)$", "", title)
    excerpt = " ".join(retained)
    if not re.search(rf"(?<!\w){re.escape(name.split()[0].rstrip(','))}(?!\w)", excerpt, re.I):
        return None
    return {
        "name": name,
        "founding_year": int(year),
        "revision_url": f"https://en.wikipedia.org/wiki/Special:PermanentLink/{rev['revid']}",
        "source_title": title,
        "revision_timestamp_utc": rev["timestamp"],
        "founding_evidence": infobox,
        "edited_text": excerpt,
        "edit_note": "Retained complete lead sentences without year numerals or founding/chronology wording. Excluded the infobox and remaining lead. Normalized whitespace and removed empty parentheses.",
        "license_url": LICENSE,
    }


def can_pair(articles):
    if len({a["founding_year"] for a in articles}) != 3:
        return False
    for a, b in itertools.permutations(articles, 2):
        if re.search(rf"(?<!\w){re.escape(a['name'])}(?!\w)", b["edited_text"], re.I):
            return False
    return True


def select_four(pool, rng):
    ordered = pool[:]
    rng.shuffle(ordered)

    def search(remaining, n):
        if n == 0:
            return []
        if len(remaining) < 3 * n:
            return None
        # Try each feasible triple and keep the first solution with disjoint organizations.
        for indices in itertools.combinations(range(len(remaining)), 3):
            trial = [remaining[i] for i in indices]
            if can_pair(trial):
                rest = search([a for i, a in enumerate(remaining) if i not in indices], n - 1)
                if rest is not None:
                    return [trial, *rest]
        return None

    return search(ordered, 4)


def build(cache, output):
    rng = random.Random(2026120112)
    cases = []
    for group in TITLES:
        path = cache / f"hw3_w2_{group}.json"
        pages = json.loads(path.read_bytes())["query"]["pages"]
        if group == "restaurant":
            pages.extend(json.loads((cache / "hw3_w2_restaurant_extra.json").read_bytes())["query"]["pages"])
        pool = [a for page in pages if (a := candidate(page)) is not None]
        triples = select_four(pool, rng)
        print(f"{group}: {len(pool)} eligible articles out of {len(pages)}")
        if triples is None:
            raise RuntimeError(f"Need four eligible nonoverlapping triples for {group}")
        for triple in triples:
            triple.sort(key=lambda article: article["founding_year"])
            # Rotate the target's relative founding year across the 32 bases.
            target = triple.pop(len(cases) % 3)
            cases.append({
                "base_id": f"WIKI{len(cases) + 1:02}",
                "sector": group,
                "reviewed": False,
                "target": target,
                "donor1": triple[0],
                "donor2": triple[1],
            })
    if len({case[role]["revision_url"] for case in cases for role in ROLE_NAMES}) != 96:
        raise ValueError("A source appears in two triples")
    output.mkdir(parents=True, exist_ok=True)
    draft = output / "wiki_articles_draft.json"
    review = output / "wiki_articles_review.csv"
    if draft.exists() and any(case["reviewed"] for case in json.loads(draft.read_text(encoding="utf-8"))):
        raise ValueError(f"Reviewed entries exist in {draft}. Build into another directory.")
    draft.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with review.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "base_id", "sector", "role", "name", "founding_year", "revision_url",
            "founding_evidence", "edited_text", "edit_note", "license_url",
        ])
        writer.writeheader()
        for case in cases:
            for role in ROLE_NAMES:
                article = case[role]
                writer.writerow({
                    "base_id": case["base_id"], "sector": case["sector"], "role": role,
                    **{field: article[field] for field in writer.fieldnames[3:]},
                })
    print(f"{draft} and {review}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Directory of saved public API responses")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--fetch", action="store_true", help="Fetch missing API responses into the cache")
    options = parser.parse_args()
    if options.fetch:
        options.cache.mkdir(parents=True, exist_ok=True)
        for sector, titles in {**TITLES, "restaurant_extra": RESTAURANT_EXTRA}.items():
            if not (options.cache / f"hw3_w2_{sector}.json").exists():
                fetch(sector, titles, options.cache)
    build(options.cache, options.output)
