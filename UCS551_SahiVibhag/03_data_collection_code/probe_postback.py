import re
import requests
from bs4 import BeautifulSoup

s = requests.Session()
s.headers.update({"User-Agent": "UCS551-SahiVibhag-Academic/1.0"})

for url in [
    "https://www.pib.gov.in/content/137_2_CopyrightPolicy.aspx",
    "https://www.pib.gov.in/content/138_2_TermsofUse.aspx",
]:
    r = s.get(url, timeout=20)
    soup = BeautifulSoup(r.text, "html.parser")
    body = soup.find("div", class_=re.compile("innner-page-main|content|article", re.I)) or soup.body
    txt = " ".join(body.get_text(" ", strip=True).split())
    print("POLICY:", url, r.status_code)
    print(txt[:700])
    print()

r = s.get("https://www.pib.gov.in/allRel.aspx?reg=3&lang=2", timeout=30)
soup = BeautifulSoup(r.text, "html.parser")
data = {}
for inp in soup.find_all("input", {"type": "hidden"}):
    if inp.get("name"):
        data[inp["name"]] = inp.get("value", "")
data["ctl00$Bar1$ddlregion"] = "3"
data["ctl00$Bar1$ddlLang"] = "2"
data["ctl00$ContentPlaceHolder1$ddlMinistry"] = "27"
data["ctl00$ContentPlaceHolder1$ddlday"] = "0"
data["ctl00$ContentPlaceHolder1$ddlMonth"] = "1"
data["ctl00$ContentPlaceHolder1$ddlYear"] = "2025"
data["__EVENTTARGET"] = "ctl00$ContentPlaceHolder1$ddlMinistry"
data["__EVENTARGUMENT"] = ""
data["__LASTFOCUS"] = ""

rp = s.post("https://www.pib.gov.in/allRel.aspx?reg=3&lang=2", data=data, timeout=30)
sp = BeautifulSoup(rp.text, "html.parser")
links = sp.find_all("a", href=re.compile(r"PRID=", re.I))
print("POSTBACK HI AGRI 2025-01 LINKS:", len(links))
for a in links[:5]:
    print(" ", a["href"], "|", a.get_text(strip=True)[:90])

if links:
    href = links[0]["href"]
    pr_url = href if href.startswith("http") else "https://www.pib.gov.in" + href
    rd = s.get(pr_url, timeout=30)
    sd = BeautifulSoup(rd.text, "html.parser")
    print("\nDETAIL SAMPLE:", pr_url, rd.status_code)
    for tag in ["MinistryNameSubhead", "lblReleaseId", "lblPrTitle", "PrDateTime", "PDate", "lblSubtitle"]:
        el = sd.find(id=re.compile(tag, re.I)) or sd.find(class_=re.compile(tag, re.I))
        if el:
            print(f"  {tag}: {el.get_text(' ', strip=True)[:120]}")
    pr_body = sd.find("div", class_=re.compile("innner-page-main|ReleaseLang|content", re.I))
    if pr_body:
        print("  BODY LEN:", len(pr_body.get_text(" ", strip=True)))
        print("  BODY HEAD:", pr_body.get_text(" ", strip=True)[:250])

rpa = s.get("https://www.pib.gov.in/allRel.aspx?reg=17&lang=6", timeout=30)
spa = BeautifulSoup(rpa.text, "html.parser")
sel_pa = spa.find("select", id="ContentPlaceHolder1_ddlMinistry")
print("\nPUNJABI MINISTRIES (reg=17, lang=6):", len(sel_pa.find_all("option")) if sel_pa else 0)
if sel_pa:
    for o in sel_pa.find_all("option"):
        v = o.get("value", "")
        if v in {"27", "31", "23", "8", "15", "69", "43", "21", "1336", "39"}:
            print(f"  {v} | {o.get_text(strip=True)}")
