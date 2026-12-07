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
        self.assertIn("Tanveer Associates", widget_response.text)


if __name__ == "__main__":
    unittest.main()
