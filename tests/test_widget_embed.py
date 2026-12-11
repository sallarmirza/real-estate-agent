import unittest
from pathlib import Path

from fastapi import FastAPI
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
        self.assertIn("NourDoc", widget_response.text)
        self.assertNotIn("Tanveer Associates", widget_response.text)

    def test_nourdoc_live_dashboard_page_is_served(self):
        frontend = Path(__file__).resolve().parents[1] / "frontend"
        app = FastAPI()

        @app.get("/dashboard")
        def dashboard():
            return (frontend / "dashboard.html").read_text(encoding="utf-8")

        with TestClient(app) as client:
            response = client.get("/dashboard")

        self.assertEqual(response.status_code, 200)
        self.assertIn("NourDoc Live Lead Dashboard", response.text)
        self.assertIn("/estate/dashboard/stream", response.text)
        self.assertIn("Live Inquiries", response.text)
        self.assertIn("<th>Summary</th>", response.text)
        self.assertIn("<th>Phone</th>", response.text)
        self.assertIn("<th>Email</th>", response.text)


if __name__ == "__main__":
    unittest.main()
