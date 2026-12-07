import os
import unittest
from unittest.mock import patch

os.environ.setdefault("OPENAI_API_KEY", "unit-test-key")

from langchain_core.documents import Document

from knowledge_base import retriever
from knowledge_base.company_data import get_company_documents
from memory import long_term_memory
from conversation_layer import tools
from conversation_layer.tools import _looks_like_valid_phone, _merge_lead_notes


class _EmptyVectorStore:
    def as_retriever(self, search_kwargs):
        self.search_kwargs = search_kwargs
        return self

    def invoke(self, query):
        self.query = query
        return []


class _FakeCursor:
    def fetchone(self):
        return None


class _FakeConnection:
    def __init__(self):
        self.statements = []

    def execute(self, statement, _params=None):
        self.statements.append(statement)
        self.params = _params
        return _FakeCursor()

    def commit(self):
        pass


class _FakePool:
    def __init__(self, connection):
        self._connection = connection

    def connection(self):
        return self

    def __enter__(self):
        return self._connection

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self.exception = (_exc_type, _exc_value, _traceback)
        return False


class RagAndLeadCaptureTests(unittest.TestCase):
    def test_exact_area_search_returns_every_matching_source_record(self):
        source_matches = [
            document
            for document in get_company_documents()
            if "faisal hills" in document.page_content.casefold()
            or "faisal hills" in str(document.metadata).casefold()
        ]

        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents("Faisal Hills", top_k=1)

        self.assertGreater(len(source_matches), 1)
        self.assertTrue(
            {(doc.metadata["category"], doc.metadata["index"]) for doc in source_matches}
            <= {
                (doc.metadata["category"], doc.metadata["index"])
                for doc in results
            }
        )
        self.assertGreater(len(results), 1)

    def test_context_retains_source_metadata(self):
        context = retriever.format_context([
            Document(
                page_content="Verified project detail.",
                metadata={
                    "source": "company_knowledge_base",
                    "category": "Project Locations",
                    "index": 3,
                },
            )
        ])

        self.assertIn("source=company_knowledge_base", context)
        self.assertIn("category=Project Locations", context)
        self.assertIn("index=3", context)
        self.assertIn("Verified project detail.", context)

    def test_partial_inquiry_is_upserted_before_contact_is_collected(self):
        connection = _FakeConnection()
        saved_lead = {
            "user_id": "web-session",
            "platform": "web",
            "name": None,
            "phone": None,
            "city_or_area": "Faisal Hills",
        }

        with (
            patch.object(long_term_memory, "_get_pool", return_value=_FakePool(connection)),
            patch.object(long_term_memory, "get_lead", return_value=saved_lead),
        ):
            result = long_term_memory.upsert_lead(
                user_id="web-session",
                platform="web",
                city_or_area="Faisal Hills",
            )

        self.assertEqual(result, saved_lead)
        self.assertTrue(any("INSERT INTO leads" in sql for sql in connection.statements))
        self.assertTrue(any("ON CONFLICT (user_id, platform) DO UPDATE" in sql for sql in connection.statements))

    def test_phone_validation_rejects_non_phone_text_and_unreasonable_length(self):
        self.assertTrue(_looks_like_valid_phone("+92 300 1234567"))
        self.assertFalse(_looks_like_valid_phone("abc1234567890"))
        self.assertFalse(_looks_like_valid_phone("1234567890123456"))

    def test_additional_requirements_are_preserved_in_existing_notes(self):
        notes = _merge_lead_notes(
            None,
            None,
            "5 Marla",
            "buying",
            "Near a school",
        )

        self.assertIn("Property size: 5 Marla", notes)
        self.assertIn("Requirement: buying", notes)
        self.assertIn("Additional requirements: Near a school", notes)

    def test_lead_tool_saves_inquiry_and_keeps_uncollected_contact_fields_visible(self):
        state = {
            "user_id": "web-session",
            "platform": "web",
            "messages": [],
        }
        saved_lead = {"user_id": "web-session", "platform": "web"}

        with patch.object(tools, "upsert_lead", return_value=saved_lead) as save:
            command = tools.save_lead_info.func(
                city_or_area="Faisal Hills",
                property_size="5 Marla",
                buying_selling_requirement="buying",
                additional_requirements="Near a school",
                state=state,
                tool_call_id="tool-call",
            )

        status = command.update["messages"][0].content
        self.assertIn("Property inquiry saved in the CRM", status)
        self.assertIn("name and phone", status)
        self.assertNotIn("Lead saved.", status)
        self.assertIn("Property size: 5 Marla", save.call_args.kwargs["notes"])
        self.assertEqual(command.update["property_size"], "5 Marla")

    def test_lead_tool_does_not_claim_success_when_crm_returns_no_record(self):
        state = {
            "user_id": "web-session",
            "platform": "web",
            "messages": [],
        }

        with patch.object(tools, "upsert_lead", return_value=None):
            command = tools.save_lead_info.func(
                city_or_area="Faisal Hills",
                state=state,
                tool_call_id="tool-call",
            )

        status = command.update["messages"][0].content
        self.assertIn("CRM did not confirm", status)
        self.assertNotIn("inquiry saved in the CRM", status)

    def test_lead_tool_surfaces_crm_failures(self):
        state = {
            "user_id": "web-session",
            "platform": "web",
            "messages": [],
        }

        with patch.object(tools, "upsert_lead", side_effect=RuntimeError("database unavailable")):
            with self.assertRaisesRegex(RuntimeError, "database unavailable"):
                tools.save_lead_info.func(
                    city_or_area="Faisal Hills",
                    state=state,
                    tool_call_id="tool-call",
                )


if __name__ == "__main__":
    unittest.main()
