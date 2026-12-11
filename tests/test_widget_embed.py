import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.testclient import TestClient


class WidgetEmbedTests(unittest.TestCase):
    def test_static_mount_serves_loader_and_existing_chat_interface(self):
        frontend = Path(__file__).resolve().parents[1] / "frontend"
        app = FastAPI()
        app.mount(
            "/widget",
            StaticFiles(directory=str(frontend), html=True),
            name="widget",
        )

        with TestClient(app) as client:
            loader_response = client.get("/widget/embed.js")
            widget_response = client.get("/widget/")

        self.assertEqual(loader_response.status_code, 200)
        self.assertIn("leadhive-widget-frame", loader_response.text)
        self.assertEqual(widget_response.status_code, 200)
        self.assertIn("Tashfeen Immigration Solutions", widget_response.text)
        self.assertNotIn("Tanveer Associates", widget_response.text)

    def test_tashfeen_live_dashboard_page_is_served(self):
        frontend = Path(__file__).resolve().parents[1] / "frontend"
        app = FastAPI()

        @app.get("/dashboard", response_class=HTMLResponse)
        def dashboard():
            return (frontend / "dashboard.html").read_text(encoding="utf-8")

        with TestClient(app) as client:
            response = client.get("/dashboard")

        self.assertEqual(response.status_code, 200)
        self.assertIn("<title>Tashfeen | Live Inquiry Dashboard</title>", response.text)
        self.assertIn("Lead overview", response.text)
        self.assertIn("/estate/dashboard/stream", response.text)
        self.assertIn("Live inquiries", response.text)
        self.assertIn('id="leadSearch"', response.text)
        self.assertIn('id="platformTabs"', response.text)
        self.assertIn('id="leadsBody"', response.text)
        self.assertIn('scope="col">Phone</th>', response.text)
        self.assertIn('scope="col">Destination</th>', response.text)
        self.assertIn('scope="col">Visa / immigration type</th>', response.text)
        self.assertIn('scope="col">Budget</th>', response.text)
        self.assertIn('scope="col">Preferred calling time</th>', response.text)
        self.assertIn("lead.preferred_call_time", response.text)
        self.assertIn('scope="col">Additional info</th>', response.text)
        self.assertIn('scope="col">Conversation summary</th>', response.text)
        self.assertIn("lead.summary", response.text)
        self.assertIn('<ul class="summary-list">', response.text)
        self.assertNotIn(".slice(0, 5)", response.text)


if __name__ == "__main__":
    unittest.main()
