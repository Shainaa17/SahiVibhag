import requests
from bs4 import BeautifulSoup

s = requests.Session()
s.headers.update({"User-Agent": "UCS551-SahiVibhag-Academic/1.0"})

r = s.get("https://www.pib.gov.in/allRel.aspx?reg=3&lang=2", timeout=30)
soup = BeautifulSoup(r.text, "html.parser")
print("--- ALL MINISTRIES (reg=3, lang=2) ---")
sel = soup.find("select", id="ContentPlaceHolder1_ddlMinistry")
for o in sel.find_all("option"):
    print(f"{o.get('value')} | {o.get_text(strip=True)}")

print("\n--- REG=17 LANGUAGES ---")
r2 = s.get("https://www.pib.gov.in/allRel.aspx?reg=17&lang=1", timeout=30)
soup2 = BeautifulSoup(r2.text, "html.parser")
sel2 = soup2.find("select", id="Bar1_ddlLang")
if sel2:
    for o in sel2.find_all("option"):
        print(f"{o.get('value')} | {o.get_text(strip=True)}")

print("\n--- INDEX POLICY LINKS ---")
r3 = s.get("https://www.pib.gov.in/indexd.aspx", timeout=30)
soup3 = BeautifulSoup(r3.text, "html.parser")
for a in soup3.find_all("a", href=True):
    t = a.get_text(strip=True)
    h = a["href"]
    if any(k in t.lower() or k in h.lower() for k in ["policy", "copyright", "term", "disclaimer", "privacy"]):
        print(f"  {t} -> {h}")
