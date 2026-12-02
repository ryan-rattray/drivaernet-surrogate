"""Screenshot the running Shapash SmartApp with headless Chromium.

Usage: venv/bin/python src/screenshot_monitor.py <url> <out.png> [index]

The app pulls Bootstrap CSS and the Material Icons font from CDNs that
this VM's browser cannot tunnel to, so those two requests are
intercepted and served from local copies in /tmp/cdn (fetched with
curl). Without the Bootstrap CSS the Monitor's grid collapses into a
single stacked column.

Loads the app at 1920x1200, waits for the dataset table, types the
given _index_ into the local panel's index_id input and presses Enter
(the app updates the Local Explanation plot on index_id n_submit),
waits for the placeholder to clear, prints panel diagnostics, then
saves a full-page screenshot.
"""
import sys

from playwright.sync_api import sync_playwright

URL = sys.argv[1]
OUT = sys.argv[2]
INDEX = sys.argv[3] if len(sys.argv) > 3 else "0"


def _fulfill(path, content_type):
    def handler(route):
        route.fulfill(path=path, content_type=content_type)
    return handler


with sync_playwright() as p:
    browser = p.chromium.launch(
        args=["--no-sandbox", "--disable-dev-shm-usage"],
    )
    page = browser.new_page(viewport={"width": 1920, "height": 1200})
    page.route("**/bootstrap@5.3.6/dist/css/bootstrap.min.css",
               _fulfill("/tmp/cdn/bootstrap.min.css", "text/css"))
    page.route("**/fonts.gstatic.com/**",
               _fulfill("/tmp/cdn/materialicons.woff2", "font/woff2"))
    page.goto(URL, wait_until="domcontentloaded", timeout=120000)
    # Dataset table rows appear once the app's initial callbacks finish.
    page.wait_for_selector(".dash-table-container tbody tr",
                           timeout=180000)
    page.wait_for_timeout(8000)

    # Select the sample: type its _index_ and submit with Enter.
    idx = page.locator("#index_id")
    idx.click(timeout=15000)
    idx.fill(INDEX)
    idx.press("Enter")
    print(f"submitted index: {INDEX}", flush=True)
    try:
        page.wait_for_function(
            """() => ![...document.querySelectorAll('*')].some(
              e => e.children.length === 0 &&
                   e.textContent.includes('Select a valid single sample') &&
                   e.offsetParent !== null)""",
            timeout=60000)
        print("local placeholder cleared", flush=True)
    except Exception as e:
        print(f"PLACEHOLDER STILL VISIBLE: {e!r}", flush=True)

    # Give the local-explanation callback time to render its plot.
    page.wait_for_timeout(8000)
    try:
        page.wait_for_load_state("networkidle", timeout=30000)
    except Exception:
        pass
    page.wait_for_timeout(3000)

    diag = page.evaluate("""() => {
      const plots = [...document.querySelectorAll('.js-plotly-plot')];
      const placeholder = [...document.querySelectorAll('*')]
        .filter(e => e.children.length === 0 &&
                     e.textContent.includes('Select a valid single sample'))
        .map(e => ({visible: e.offsetParent !== null}));
      return {
        plotCount: plots.length,
        plotSizes: plots.map(d => [d.clientWidth, d.clientHeight]),
        placeholder: placeholder,
      };
    }""")
    print("DIAG:", diag, flush=True)

    page.screenshot(path=OUT, full_page=True)
    browser.close()
print("saved", OUT, flush=True)
