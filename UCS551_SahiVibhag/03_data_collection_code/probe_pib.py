import re
import requests
from bs4 import BeautifulSoup

s = requests.Session()
s.headers.update({"User-Agent": "UCS551-SahiVibhag-Academic/1.0"})

r = s.get("https://www.pib.gov.in/allRel.aspx?reg=3&lang=2", timeout=30)
print("STATUS:", r.status_code, "URL:", r.url, "LEN:", len(r.text))
soup = BeautifulSoup(r.text, "html.parser")

print("\n--- SELECTS ---")
for sel in soup.find_all("select"):
    name = sel.get("name", "")
    sid = sel.get("id", "")
    opts = [(o.get("value", ""), o.get_text(strip=True)) for o in sel.find_all("option")]
    print(f"SELECT name={name} id={sid} count={len(opts)}")
    for v, t in opts[:15]:
        print(f"  {v}: {t}")
    if len(opts) > 15:
        print(f"  ... ({len(opts)-15} more)")

print("\n--- HIDDEN INPUTS ---")
for inp in soup.find_all("input", {"type": "hidden"}):
    val = inp.get("value", "")
    print(inp.get("name"), len(val))

print("\n--- FOOTER / POLICY LINKS ---")
for a in soup.find_all("a", href=True):
    txt = a.get_text(strip=True).lower()
    href = a["href"]
    if any(k in txt for k in ["copyright", "term", "policy", "disclaimer", "privacy", "punjabi", "ਪੰਜਾਬੀ", "hindi", "हिन्दी"]):
        print(f"  {txt} -> {href}")

print("\n--- SAMPLE RELEASE LINKS ---")
links = soup.find_all("a", href=re.compile(r"PressRelease", re.I))
print("COUNT:", len(links))
for a in links[:5]:
    print(" ", a["href"], "|", a.get_text(strip=True)[:80])
