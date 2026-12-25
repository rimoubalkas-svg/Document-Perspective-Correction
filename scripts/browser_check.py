"""Optional local smoke test with installed Edge and playwright."""
import subprocess
import sys
from time import sleep
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

from src.quality_model import ROOT


def check():
    out = ROOT / "artifacts/freeze"
    out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1024})
        page.goto("http://127.0.0.1:8573")
        page.locator('input[type=file]').set_input_files(ROOT / "data/raw/document.jpg")
        page.get_by_text("Analyser et numériser", exact=True).click()
        page.get_by_text("Résultats de la numérisation", exact=True).wait_for()
        page.wait_for_timeout(1200)
        page.screenshot(path=out / "scanner.png", full_page=True)
        page.get_by_text("Évaluation du modèle", exact=True).first.click()
        page.get_by_role("heading", name="Forêt aléatoire").wait_for()
        page.wait_for_timeout(1700)
        page.screenshot(path=out / "dashboard.png", full_page=True)
        page.get_by_text("Détection sur les photos originales", exact=True).scroll_into_view_if_needed()
        page.get_by_text("Vérifiez les quatre coins même", exact=False).evaluate("el => el.scrollIntoView({block:'end'})")
        page.wait_for_timeout(1500)
        page.screenshot(path=out / "vision.png")
        page.get_by_text("Validation humaine", exact=True).first.click()
        page.get_by_text("Votre décision", exact=True).wait_for()
        page.get_by_role("heading", name="Forêt aléatoire").wait_for(state="hidden")
        page.get_by_text("Votre décision", exact=True).evaluate("el => el.scrollIntoView({block:'center'})")
        page.wait_for_timeout(1500)
        page.screenshot(path=out / "review.png")
        api = subprocess.Popen([sys.executable, "-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8574"])
        try:
            for _ in range(30):
                if api.poll() is not None:
                    raise RuntimeError("API indisponible")
                try:
                    urlopen("http://127.0.0.1:8574/health", timeout=1).close()
                    break
                except OSError:
                    sleep(.5)
            page.goto("http://127.0.0.1:8574/docs")
            page.locator(".opblock").first.wait_for(timeout=12000)
            page.screenshot(path=out / "swagger.png", full_page=True)
        finally:
            api.terminate()
            api.wait()
        browser.close()


if __name__ == "__main__":
    server = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py",
                               "--server.headless=true", "--server.address=127.0.0.1",
                               "--server.port=8573", "--browser.gatherUsageStats=false"])
    try:
        for _ in range(30):
            if server.poll() is not None:
                raise RuntimeError("Serveur indisponible")
            try:
                urlopen("http://127.0.0.1:8573/_stcore/health", timeout=1).close()
                break
            except OSError:
                sleep(.5)
        check()
    finally:
        server.terminate()
        server.wait()
