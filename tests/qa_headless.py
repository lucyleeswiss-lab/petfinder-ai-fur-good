#!/usr/bin/env python3
"""Headless QA for the FurFund static app: console errors, inference parity, layout screenshots.

    pip install playwright && playwright install chromium
    python3 web/tests/qa_headless.py          # writes docs/screenshots/ + tmp/qa_report.json

It serves ../ over a throw-away HTTP server, runs tests/selftest.html, then drives the app at
1440 px and 390 px: presets, the fix list, a simulated donation, the engagement filter and the
poster download. The paths at the top assume it is run from the repository root or anywhere else —
they are absolute so the screenshots always land in docs/screenshots/.
"""
import base64
import http.server
import json
import socketserver
import threading
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path("/workspace/work_petfinder/web")
SHOTS = Path("/workspace/work_petfinder/docs/screenshots")
SHOTS.mkdir(parents=True, exist_ok=True)


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def log_message(self, *a):
        pass


srv = socketserver.TCPServer(("127.0.0.1", 0), Handler)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{port}"
report = {}

SNAPSHOT = """() => ({
    score: document.querySelector('#score').textContent,
    chip: document.querySelector('#band').textContent,
    p30: document.querySelector('#p30').textContent,
    median: document.querySelector('#wait-median').textContent,
    band: document.querySelector('#wait-band').textContent,
    mean: document.querySelector('#wait-mean').textContent,
    dist: Array.from(document.querySelectorAll('.dist-row')).map(r => r.textContent.trim().replace(/\\s+/g,' ')),
    fixes: Array.from(document.querySelectorAll('.fix')).map(f => f.textContent.trim().replace(/\\s+/g,' ')),
    allgood: document.querySelector('.allgood') ? document.querySelector('.allgood').textContent.trim().replace(/\\s+/g,' ') : null,
    goal: document.querySelector('#goal').textContent,
    goalSub: document.querySelector('#goal-sub').textContent,
    ladder: Array.from(document.querySelectorAll('#ladder li')).map(l => l.textContent.trim().replace(/\\s+/g,' ')),
    benchmark: document.querySelector('#benchmark').textContent.trim().replace(/\\s+/g,' '),
    share: document.querySelector('#share-text').value,
    name: document.querySelector('#f-Name').value,
    errors: window.__furfundError || null,
})"""

with sync_playwright() as p:
    browser = p.chromium.launch(args=["--no-sandbox"])
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    console, errors = [], []
    page.on("console", lambda m: console.append(f"{m.type}: {m.text}"))
    page.on("pageerror", lambda e: errors.append(str(e)))

    # 1. inference self-test
    page.goto(f"{base}/tests/selftest.html", wait_until="networkidle")
    page.wait_for_function("window.__selftest !== undefined", timeout=30000)
    report["selftest"] = page.evaluate("window.__selftest")
    report["selftest_verdict"] = page.inner_text("#verdict")
    report["selftest_rows"] = page.evaluate(
        "Array.from(document.querySelectorAll('#out tbody tr')).map(r => Array.from(r.children).map(c => c.textContent.trim()))")
    page.screenshot(path=str(SHOTS / "selftest.png"), full_page=True)

    # 2. the app, default preset (adult dog, thin listing)
    page.goto(f"{base}/index.html", wait_until="networkidle")
    page.wait_for_function("window.__furfundReady === true", timeout=30000)
    page.wait_for_timeout(350)
    report["default"] = page.evaluate(SNAPSHOT)
    page.screenshot(path=str(SHOTS / "desktop-default.png"), full_page=True)
    page.locator("#score-card").screenshot(path=str(SHOTS / "score-card.png"))
    page.locator("#fixes").screenshot(path=str(SHOTS / "fixes.png"))
    page.locator("#fund").screenshot(path=str(SHOTS / "fund.png"))
    page.locator("#poster").screenshot(path=str(SHOTS / "poster.png"))

    # native-resolution poster (what the download button produces)
    data = page.evaluate("document.querySelector('#poster').toDataURL('image/png')")
    (SHOTS / "poster-native.png").write_bytes(base64.b64decode(data.split(",", 1)[1]))

    # 3. a complete listing -> fix list should be empty
    page.click(".preset:nth-child(2)")
    page.wait_for_timeout(250)
    report["complete_listing"] = page.evaluate(SNAPSHOT)
    page.screenshot(path=str(SHOTS / "desktop-complete.png"), full_page=True)

    # 4. the no-photo edge case, then apply the fix list
    page.click(".preset:nth-child(3)")
    page.wait_for_timeout(250)
    report["nophoto"] = page.evaluate(SNAPSHOT)
    page.screenshot(path=str(SHOTS / "desktop-nophoto.png"), full_page=True)
    page.click("#apply-all")
    page.wait_for_timeout(300)
    report["nophoto_after_apply"] = page.evaluate(SNAPSHOT)

    # 5. typing into the description re-scores live
    page.fill("#f-Description", "Boy was found near the night market, hungry but friendly. He walks "
              "well on a leash, knows how to sit, and has been living with three cats without a "
              "problem. He is healthy, already vaccinated, and will be neutered before adoption. " * 2)
    page.wait_for_timeout(300)
    report["after_description"] = page.evaluate(SNAPSHOT)

    # 6. donation, sponsor match and the engagement filter
    page.click(".preset:nth-child(1)")
    page.wait_for_timeout(200)
    page.click("#donate")
    page.click("#donate")
    page.click("#sim-human")
    page.click("#sim-bot")
    page.wait_for_timeout(200)
    report["fund"] = page.evaluate("""() => ({
        raised: document.querySelector('#raised').textContent,
        matched: document.querySelector('#matched-note').textContent,
        bar: document.querySelector('#bar').style.width })""")
    report["engagement"] = page.evaluate("""() => ({
        verified: document.querySelector('#v-count').textContent,
        rejected: document.querySelector('#r-count').textContent,
        credit: document.querySelector('#s-credit').textContent,
        events: Array.from(document.querySelectorAll('#events li')).map(l => l.textContent.trim().replace(/\\s+/g,' ')) })""")
    page.locator("#share .share-grid").screenshot(path=str(SHOTS / "share.png"))

    # 7. mobile
    mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2,
                              is_mobile=True, has_touch=True)
    m_console, m_errors = [], []
    mobile.on("console", lambda m: m_console.append(f"{m.type}: {m.text}"))
    mobile.on("pageerror", lambda e: m_errors.append(str(e)))
    mobile.goto(f"{base}/index.html", wait_until="networkidle")
    mobile.wait_for_function("window.__furfundReady === true", timeout=30000)
    mobile.wait_for_timeout(400)
    report["mobile"] = mobile.evaluate("""() => ({
        score: document.querySelector('#score').textContent,
        barVisible: getComputedStyle(document.querySelector('.mobilebar')).display,
        docWidth: document.documentElement.scrollWidth,
        viewport: window.innerWidth,
        overflow: document.documentElement.scrollWidth > window.innerWidth })""")
    mobile.screenshot(path=str(SHOTS / "mobile-top.png"))
    mobile.screenshot(path=str(SHOTS / "mobile-full.png"), full_page=True)
    mobile.locator("#fixes").scroll_into_view_if_needed()
    mobile.wait_for_timeout(250)
    mobile.screenshot(path=str(SHOTS / "mobile-fixes.png"))
    mobile.locator("#fund").scroll_into_view_if_needed()
    mobile.wait_for_timeout(250)
    mobile.screenshot(path=str(SHOTS / "mobile-fund.png"))

    report["console"] = {"errors": errors, "messages": [m for m in console if not m.startswith("log:")]}
    report["mobile_console"] = {"errors": m_errors, "messages": [m for m in m_console if not m.startswith("log:")]}
    browser.close()

srv.shutdown()
Path("/tmp/qa_report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
print(json.dumps({k: report[k] for k in ["selftest", "selftest_verdict", "fund", "engagement",
                                         "mobile", "console", "mobile_console"]}, indent=1)[:3000])
