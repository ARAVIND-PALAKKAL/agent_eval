"""Browser checks for agentboard. Needs: pip install playwright && playwright install chromium.
Start the app first:  python app.py --runs demo/runs --port 5055
Run:                  python tests/e2e_check.py
"""
from playwright.sync_api import sync_playwright

URL = "http://localhost:5055/"
fails = []


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        fails.append(name)


with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page()
    errors = []
    pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    pg.goto(URL)
    pg.wait_for_selector("#h-over")
    check("no console errors on load", not errors)
    check("page has one h1 and a main landmark", pg.locator("h1").count() == 1 and pg.locator("main").count() == 1)
    check("live region announces the loaded run", "trials" in pg.inner_text("#live"))

    # Keyboard only: skip link, then reach a 'View trials' button and open a trial.
    pg.keyboard.press("Tab")
    check("first Tab lands on the skip link", pg.evaluate("document.activeElement.className") == "skip")
    for _ in range(40):
        pg.keyboard.press("Tab")
        if "View trials for" in (pg.evaluate("document.activeElement.getAttribute('aria-label')") or ""):
            break
    check("Tab reaches a 'View trials' button", "View trials for" in (pg.evaluate("document.activeElement.getAttribute('aria-label')") or ""))
    pg.keyboard.press("Enter")
    pg.wait_for_selector("text=Trials (")
    for _ in range(40):
        pg.keyboard.press("Tab")
        if "Open trial" in (pg.evaluate("document.activeElement.getAttribute('aria-label')") or ""):
            break
    label = pg.evaluate("document.activeElement.getAttribute('aria-label')")
    check("Tab reaches an 'Open trial' button", "Open trial" in (label or ""))
    pg.keyboard.press("Enter")
    pg.wait_for_selector("dialog[open]")
    check("dialog opens and has an accessible name", pg.get_attribute("dialog", "aria-labelledby") == "dlgTitle" and pg.inner_text("#dlgTitle") != "")
    inside = pg.evaluate("document.querySelector('dialog').contains(document.activeElement)")
    check("focus moves into the dialog", inside)
    pg.keyboard.press("Escape")
    pg.wait_for_timeout(200)
    check("Escape closes the dialog", pg.evaluate("!document.querySelector('dialog').open"))
    check("focus returns to the button that opened it", pg.evaluate("document.activeElement.getAttribute('aria-label')") == label)

    # Status is never colour-only: every chip has text.
    check("every status chip has text", pg.evaluate("[...document.querySelectorAll('.chip')].every(c => c.textContent.trim().length > 2)"))
    # No horizontal scroll at 320 px wide.
    m = b.new_page(viewport={"width": 320, "height": 700})
    m.goto(URL)
    m.wait_for_selector("#h-over")
    check("no horizontal scroll at 320 px", not m.evaluate("document.documentElement.scrollWidth > window.innerWidth"))
    # Text zoom 200%.
    z = b.new_page(viewport={"width": 640, "height": 800})
    z.goto(URL)
    z.wait_for_selector("#h-over")
    z.add_style_tag(content="html{font-size:200%}")
    check("no horizontal scroll with 200% text", not z.evaluate("document.documentElement.scrollWidth > window.innerWidth"))
    b.close()

print("\n%d failed" % len(fails) if fails else "\nall checks passed")
raise SystemExit(1 if fails else 0)
