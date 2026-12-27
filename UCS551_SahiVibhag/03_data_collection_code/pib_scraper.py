import argparse
import json
import os
import random
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.pib.gov.in"
USER_AGENT = "UCS551-SahiVibhag-Academic/1.0 (Thapar Institute; educational research)"

MINISTRIES = {
    "27": "Agriculture",
    "31": "Health",
    "23": "Railways",
    "8": "Education",
    "15": "Finance",
    "69": "Road Transport",
    "43": "Rural Development",
    "21": "Labour",
}

BACKUP_MINISTRIES = {
    "1336": "Jal Shakti",
    "39": "Consumer Affairs",
}


def detect_script_language(text):
    devanagari = 0
    gurmukhi = 0
    latin = 0
    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F:
            devanagari += 1
        elif 0x0A00 <= code <= 0x0A7F:
            gurmukhi += 1
        elif (0x0041 <= code <= 0x005A) or (0x0061 <= code <= 0x007A):
            latin += 1
    total = devanagari + gurmukhi + latin
    if total == 0:
        return "unknown"
    if gurmukhi / total >= 0.35:
        return "pa"
    if devanagari / total >= 0.35:
        return "hi"
    if latin / total >= 0.50:
        return "en"
    return "mixed"


def make_session():
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def polite_request(session, method, url, delay=1.5, retries=3, **kwargs):
    for attempt in range(retries):
        try:
            time.sleep(delay)
            if method == "GET":
                resp = session.get(url, timeout=30, **kwargs)
            else:
                resp = session.post(url, timeout=30, **kwargs)
            if resp.status_code == 200:
                return resp.text
            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(delay * (2 ** attempt))
        except Exception:
            time.sleep(delay * (2 ** attempt))
    return None


def extract_hidden_fields(html):
    soup = BeautifulSoup(html, "html.parser")
    data = {}
    for inp in soup.find_all("input", {"type": "hidden"}):
        name = inp.get("name")
        if name:
            data[name] = inp.get("value", "")
    return data


def parse_listing_links(html, ministry_id, ministry_label, lang_code, reg_id, year, month):
    soup = BeautifulSoup(html, "html.parser")
    items = []
    seen = set()
    for a in soup.find_all("a", href=re.compile(r"PRID=(\d+)", re.I)):
        m = re.search(r"PRID=(\d+)", a["href"], re.I)
        if not m:
            continue
        prid = m.group(1)
        if prid in seen:
            continue
        seen.add(prid)
        title = " ".join(a.get_text(" ", strip=True).split())
        if not title:
            continue
        items.append({
            "prid": prid,
            "ministry_id": ministry_id,
            "ministry": ministry_label,
            "lang_param": lang_code,
            "reg_id": reg_id,
            "year": year,
            "month": month,
            "list_title": unicodedata.normalize("NFC", title),
            "list_url": f"{BASE_URL}/PressReleaseDetail.aspx?PRID={prid}",
            "iframe_url": f"{BASE_URL}/PressReleaseIframePage.aspx?PRID={prid}",
            "scraped_at": datetime.now(timezone.utc).isoformat(),
        })
    return items


def parse_release_iframe(html, meta):
    soup = BeautifulSoup(html, "html.parser")
    min_el = soup.find(id="MinistryName") or soup.find(class_=re.compile("MinistryNameSubhead", re.I))
    title_el = soup.find(id="Titleh2") or soup.find("h2")
    sub_el = soup.find(id="Subtitleh3")
    date_el = soup.find(id="PrDateTime") or soup.find(class_=re.compile("ReleaseDateSubHeaddateTime", re.I))

    ministry_heading = " ".join(min_el.get_text(" ", strip=True).split()) if min_el else ""
    title = " ".join(title_el.get_text(" ", strip=True).split()) if title_el else ""
    subtitle = " ".join(sub_el.get_text(" ", strip=True).split()) if sub_el else ""
    date_raw = " ".join(date_el.get_text(" ", strip=True).split()) if date_el else ""

    rel_lang_div = soup.find(class_="ReleaseLang")
    linked_prids = []
    if rel_lang_div:
        for a in rel_lang_div.find_all("a", href=True):
            m = re.search(r"PRID=(\d+)", a["href"], re.I)
            if m:
                linked_prids.append(m.group(1))
        rel_lang_div.decompose()

    for tag in soup.find_all(["script", "style", "noscript", "footer", "nav"]):
        tag.decompose()

    paragraphs = []
    for p in soup.find_all("p"):
        txt = " ".join(p.get_text(" ", strip=True).split())
        if len(txt) < 15:
            continue
        if any(skip in txt for skip in ["Read this release in:", "इस विज्ञप्ति को इन भाषाओं में", "ਇਸ ਰਿਲੀਜ਼ ਨੂੰ ਇਨ੍ਹਾਂ ਭਾਸ਼ਾਵਾਂ ਵਿੱਚ", "PIB Headquarters", "Release ID:"]):
            continue
        paragraphs.append(txt)

    if not paragraphs:
        body_divs = soup.find_all("div", class_=re.compile("innner-page-main|content", re.I))
        for d in body_divs:
            txt = " ".join(d.get_text(" ", strip=True).split())
            if len(txt) >= 40:
                paragraphs.append(txt)
                break

    body = "\n".join(paragraphs)
    if not title:
        title = meta.get("list_title", "")

    title = unicodedata.normalize("NFC", title)
    subtitle = unicodedata.normalize("NFC", subtitle)
    body = unicodedata.normalize("NFC", body)
    ministry_heading = unicodedata.normalize("NFC", ministry_heading)
    detected_lang = detect_script_language(f"{title} {body}")

    pub_date = ""
    dm = re.search(r"(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})", date_raw)
    if dm:
        try:
            pub_date = datetime.strptime(dm.group(1), "%d %b %Y").strftime("%Y-%m-%d")
        except Exception:
            pub_date = ""

    return {
        "prid": meta["prid"],
        "ministry_id": meta["ministry_id"],
        "ministry": meta["ministry"],
        "ministry_heading": ministry_heading,
        "year": meta["year"],
        "month": meta["month"],
        "pub_date": pub_date,
        "date_raw": date_raw,
        "title": title,
        "subtitle": subtitle,
        "body": body,
        "detected_lang": detected_lang,
        "expected_lang": "hi" if meta["lang_param"] == "2" else "pa",
        "linked_prids": linked_prids,
        "source_url": meta["list_url"],
        "iframe_url": meta["iframe_url"],
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }


def load_jsonl_keys(path, key_fn):
    seen = set()
    if not path.exists():
        return seen
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                seen.add(key_fn(obj))
            except Exception:
                continue
    return seen


def collect_links(out_dir, reg_id, lang_code, ministries, years, months, delay, tag, max_per_month=0):
    links_path = out_dir / f"links_{tag}.jsonl"
    done_path = out_dir / f"links_{tag}_done.txt"
    done_keys = set()
    if done_path.exists():
        done_keys = set(x.strip() for x in done_path.read_text(encoding="utf-8").splitlines() if x.strip())

    seen_prids = load_jsonl_keys(links_path, lambda o: o["prid"])
    session = make_session()
    list_url = f"{BASE_URL}/allRel.aspx?reg={reg_id}&lang={lang_code}"
    base_html = polite_request(session, "GET", list_url, delay=delay)
    if not base_html:
        print(f"[{tag}] Failed to fetch initial listing page", flush=True)
        return links_path
    hidden = extract_hidden_fields(base_html)

    total_tasks = len(ministries) * len(years) * len(months)
    done_count = 0
    added = 0
    with links_path.open("a", encoding="utf-8") as lf, done_path.open("a", encoding="utf-8") as df:
        for mid, mlabel in ministries.items():
            for yr in years:
                for mo in months:
                    key = f"{mid}|{yr}|{mo}"
                    done_count += 1
                    if key in done_keys:
                        continue
                    payload = dict(hidden)
                    payload["ctl00$Bar1$ddlregion"] = str(reg_id)
                    payload["ctl00$Bar1$ddlLang"] = str(lang_code)
                    payload["ctl00$ContentPlaceHolder1$ddlMinistry"] = str(mid)
                    payload["ctl00$ContentPlaceHolder1$ddlday"] = "0"
                    payload["ctl00$ContentPlaceHolder1$ddlMonth"] = str(mo)
                    payload["ctl00$ContentPlaceHolder1$ddlYear"] = str(yr)
                    payload["__EVENTTARGET"] = "ctl00$ContentPlaceHolder1$ddlMinistry"
                    payload["__EVENTARGUMENT"] = ""
                    payload["__LASTFOCUS"] = ""

                    resp_html = polite_request(session, "POST", list_url, delay=delay, data=payload)
                    if resp_html is None:
                        fresh = polite_request(session, "GET", list_url, delay=delay)
                        if fresh:
                            hidden = extract_hidden_fields(fresh)
                        continue
                    new_hidden = extract_hidden_fields(resp_html)
                    if "__VIEWSTATE" in new_hidden:
                        hidden = new_hidden

                    items = parse_listing_links(resp_html, mid, mlabel, lang_code, reg_id, yr, mo)
                    if max_per_month > 0 and len(items) > max_per_month:
                        rng = random.Random(42 + int(mid) + yr * 100 + mo)
                        items = rng.sample(items, max_per_month)
                    new_here = 0
                    for item in items:
                        if item["prid"] not in seen_prids:
                            seen_prids.add(item["prid"])
                            lf.write(json.dumps(item, ensure_ascii=False) + "\n")
                            new_here += 1
                            added += 1
                    lf.flush()
                    df.write(key + "\n")
                    df.flush()
                    if done_count % 20 == 0 or done_count == total_tasks:
                        print(f"[{tag}] listing {done_count}/{total_tasks} key={key} found={len(items)} new={new_here} total_new={added}", flush=True)
    return links_path


def fetch_details(out_dir, links_path, tag, delay, cap_per_ministry_period=None, seed=42):
    raw_path = out_dir / f"raw_{tag}.jsonl"
    cache_dir = out_dir / "cache_html" / tag
    cache_dir.mkdir(parents=True, exist_ok=True)
    done_prids = load_jsonl_keys(raw_path, lambda o: o["prid"])

    items = []
    if not links_path.exists():
        return raw_path
    with links_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    items.append(json.loads(line))
                except Exception:
                    pass

    rng = random.Random(seed)
    if cap_per_ministry_period:
        buckets = {}
        for it in items:
            yr, mo = int(it["year"]), int(it["month"])
            if yr <= 2025:
                per = "train"
            elif mo <= 6:
                per = "val"
            else:
                per = "test"
            bk = (it["ministry"], per)
            buckets.setdefault(bk, []).append(it)
        selected = []
        for bk, blist in sorted(buckets.items()):
            rng.shuffle(blist)
            cap = cap_per_ministry_period.get(bk[1], len(blist))
            selected.extend(blist[:cap])
        items = selected

    rng.shuffle(items)
    todo = [it for it in items if it["prid"] not in done_prids]
    print(f"[{tag}] detail fetch: selected={len(items)} already_done={len(items)-len(todo)} todo={len(todo)}", flush=True)

    session = make_session()
    fetched = 0
    errors = 0
    with raw_path.open("a", encoding="utf-8") as rf:
        for idx, meta in enumerate(todo, 1):
            prid = meta["prid"]
            cache_file = cache_dir / f"{prid}.html"
            html = None
            if cache_file.exists():
                html = cache_file.read_text(encoding="utf-8", errors="ignore")
            else:
                html = polite_request(session, "GET", meta["iframe_url"], delay=delay)
                if html:
                    cache_file.write_text(html, encoding="utf-8")
            if not html:
                errors += 1
                continue
            rec = parse_release_iframe(html, meta)
            rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            rf.flush()
            fetched += 1
            if idx % 50 == 0 or idx == len(todo):
                print(f"[{tag}] details {idx}/{len(todo)} fetched={fetched} errors={errors}", flush=True)
    return raw_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="UCS551_SahiVibhag/01_raw_dataset")
    parser.add_argument("--lang", choices=["hi", "pa"], required=True)
    parser.add_argument("--mode", choices=["links", "details", "both"], default="both")
    parser.add_argument("--years", default="2023,2024,2025,2026")
    parser.add_argument("--months", default="1,2,3,4,5,6,7,8,9,10,11,12")
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--cap-train", type=int, default=0)
    parser.add_argument("--cap-val", type=int, default=0)
    parser.add_argument("--cap-test", type=int, default=0)
    parser.add_argument("--max-per-month", type=int, default=0)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    years = [int(x) for x in args.years.split(",") if x.strip()]
    months = [int(x) for x in args.months.split(",") if x.strip()]

    if args.lang == "hi":
        reg_id, lang_code, tag = "3", "2", "hindi"
    else:
        reg_id, lang_code, tag = "17", "6", "punjabi"

    links_path = out_dir / f"links_{tag}.jsonl"
    if args.mode in ("links", "both"):
        links_path = collect_links(
            out_dir, reg_id, lang_code, MINISTRIES, years, months, args.delay, tag, args.max_per_month
        )
    if args.mode in ("details", "both"):
        caps = None
        if args.cap_train > 0 or args.cap_val > 0 or args.cap_test > 0:
            caps = {
                "train": args.cap_train if args.cap_train > 0 else 10**9,
                "val": args.cap_val if args.cap_val > 0 else 10**9,
                "test": args.cap_test if args.cap_test > 0 else 10**9,
            }
        fetch_details(out_dir, links_path, tag, args.delay, caps)


if __name__ == "__main__":
    main()
