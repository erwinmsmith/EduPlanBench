"""Software-only fixture. No browser responses are included in any study."""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright
from receipt import verify


def main():
    with sync_playwright() as p:
        mac = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
        b = p.chromium.launch(
            headless=True, **({"executable_path": str(mac)} if mac.exists() else {})
        )
        for arm in range(4):
            w = 390 if arm % 2 else 1180
            page = b.new_page(viewport={"width": w, "height": 920})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(Path(__file__).with_name("studio.html").resolve().as_uri())
            page.locator("#consent").check()
            page.locator("#start").click()
            page.evaluate("(value)=>{state.arm=value;save()}", arm)
            for stage in range(5):
                if stage:
                    page.locator("#next").click()
                if stage == 1:
                    page.reload()
                for iteration in range(32):
                    action = page.evaluate("state.stage")
                    if action == "done":
                        break
                    if action == "explain":
                        page.locator("#continue").click()
                        continue
                    if action == "revise" and iteration % 2:
                        page.reload()
                    page.evaluate("""()=>{let q=state.q;
                        let target=state.stage==="revise"||q.j%2===0?q.correct:(q.correct+1)%4;
                        document.querySelectorAll(".option")[target].click();document.getElementById("submit").click()}""")
                assert page.evaluate("state.stage") == "done" and not errors
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            with page.expect_download() as export:
                page.locator("#export").click()
            rows = verify(json.loads(export.value.path().read_text()))
            assert len(rows) == 5 and all(r["completed"] for r in rows)
            page.close()
            print("PASS: software fixture", arm, w)
        b.close()


if __name__ == "__main__":
    main()
