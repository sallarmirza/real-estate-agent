import os
import re
import unittest
from unittest.mock import patch

os.environ.setdefault("OPENAI_API_KEY", "unit-test-key")

from langchain_core.documents import Document

from knowledge_base import retriever
from knowledge_base.company_data import (
    get_company_documents,
    get_project_stage_documents,
    get_residential_documents,
)
from memory import long_term_memory
from conversation_layer import tools
from conversation_layer.system_prompt import build_system_prompt
from conversation_layer.tools import _looks_like_valid_phone, _merge_lead_notes


class _EmptyVectorStore:
    def as_retriever(self, search_kwargs):
        self.search_kwargs = search_kwargs
        return self

    def invoke(self, query):
        self.query = query
        return []


class _SemanticVectorStore(_EmptyVectorStore):
    def __init__(self, documents):
        self.documents = documents

    def invoke(self, query):
        self.query = query
        return self.documents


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

    def test_singular_plot_search_finds_plural_plot_source_records(self):
        source_matches = [
            document
            for document in get_company_documents()
            if (
                re.search(r"\bplots?\b", document.page_content, re.IGNORECASE)
                and document.metadata.get("category") != "Lead Qualification Questions"
            )
        ]

        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents("plot", top_k=1)

        source_keys = {
            (document.metadata["category"], document.metadata["index"])
            for document in source_matches
        }
        result_keys = {
            (document.metadata["category"], document.metadata["index"])
            for document in results
        }
        self.assertTrue(source_keys)
        self.assertEqual(source_keys, result_keys)
        self.assertNotIn(
            "Lead Qualification Questions",
            {document.metadata.get("category") for document in results},
        )

    def test_exact_project_phrase_excludes_partial_name_collisions(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents("Eaden Heights", top_k=1)

        self.assertTrue(results)
        self.assertTrue(
            all(
                "eaden heights"
                in (document.page_content + str(document.metadata)).casefold()
                for document in results
            )
        )

    def test_area_and_property_query_uses_the_full_area_phrase(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "Faisal Hills plot locations",
                top_k=1,
            )

        self.assertTrue(results)
        self.assertTrue(
            all(
                "faisal hills"
                in (document.page_content + str(document.metadata)).casefold()
                for document in results
            )
        )

    def test_location_phrase_does_not_match_a_similar_area_name(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents("Faisal Town plot", top_k=1)

        self.assertTrue(results)
        self.assertTrue(
            all(
                "faisal town"
                in (document.page_content + str(document.metadata)).casefold()
                for document in results
            )
        )

    def test_residential_lookup_scopes_to_named_project_when_provided(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "residential Eaden Heights",
                top_k=1,
            )

        self.assertTrue(results)
        self.assertTrue(
            all(
                "eaden heights"
                in (document.page_content + str(document.metadata)).casefold()
                for document in results
            )
        )

    def test_status_lookup_scopes_to_named_project_when_provided(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "Is Eaden Heights ongoing?",
                top_k=1,
            )

        self.assertTrue(results)
        self.assertTrue(
            all(
                "eaden heights"
                in (document.page_content + str(document.metadata)).casefold()
                for document in results
            )
        )

    def test_area_city_query_keeps_records_with_the_specific_area_identifier(self):
        source_matches = [
            document
            for document in get_company_documents()
            if re.search(
                r"(?<!\w)e-11(?:/\d+)?(?!\w)",
                document.page_content + " " + str(document.metadata),
                re.IGNORECASE,
            )
        ]

        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents("E-11 Islamabad", top_k=1)

        source_keys = {
            (document.metadata["category"], document.metadata["index"])
            for document in source_matches
        }
        result_keys = {
            (document.metadata["category"], document.metadata["index"])
            for document in results
        }
        self.assertTrue(source_keys)
        self.assertTrue(source_keys <= result_keys)

    def test_broad_residential_query_returns_complete_source_directory(self):
        source_documents = get_residential_documents()

        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents("residential properties", top_k=1)

        source_keys = {
            (document.metadata["category"], document.metadata["index"])
            for document in source_documents
        }
        result_keys = {
            (document.metadata["category"], document.metadata["index"])
            for document in results
        }
        self.assertTrue(source_keys)
        self.assertEqual(source_keys, result_keys)

    def test_stage_query_applies_location_filter_to_stage_records(self):
        source_matches = [
            document
            for document in get_project_stage_documents("ongoing")
            if "islamabad" in document.page_content.casefold()
        ]

        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "ongoing projects in Islamabad",
                top_k=1,
            )

        source_keys = {
            (document.metadata["category"], document.metadata["index"])
            for document in source_matches
        }
        result_keys = {
            (document.metadata["category"], document.metadata["index"])
            for document in results
        }
        self.assertTrue(source_keys)
        self.assertEqual(source_keys, result_keys)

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

    def test_semantic_search_remains_a_fallback_when_no_exact_source_matches(self):
        semantic_document = Document(
            page_content="A matching semantic result.",
            metadata={"source": "indexed_document"},
        )
        store = _SemanticVectorStore([semantic_document])

        with patch.object(retriever, "_store", store):
            results = retriever.retrieve_documents("unindexed phrase", top_k=2)

        self.assertEqual(results, [semantic_document])
        self.assertEqual(store.query, "unindexed phrase")
        self.assertEqual(store.search_kwargs, {"k": 2})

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

    def test_contact_refusal_is_saved_without_reprompting_for_contact_or_callback(self):
        state = {
            "user_id": "web-session",
            "platform": "web",
            "messages": [],
        }
        saved_lead = {"user_id": "web-session", "platform": "web"}

        with patch.object(tools, "upsert_lead", return_value=saved_lead) as save:
            command = tools.save_lead_info.func(
                contact_sharing_declined=True,
                state=state,
                tool_call_id="tool-call",
            )

        status = command.update["messages"][0].content
        self.assertIn("declined contact sharing", status)
        self.assertNotIn("name and phone", status)
        self.assertNotIn("preferred_call_time", status)
        self.assertIn("Contact sharing: declined", save.call_args.kwargs["notes"])
        self.assertTrue(command.update["contact_sharing_declined"])

    def test_later_contact_details_clear_contact_refusal(self):
        state = {
            "user_id": "web-session",
            "platform": "web",
            "messages": [],
            "contact_sharing_declined": True,
            "lead_notes": "Contact sharing: declined",
        }

        with patch.object(
            tools, "upsert_lead", return_value={"user_id": "web-session"}
        ) as save:
            command = tools.save_lead_info.func(
                name="Ali",
                phone="+92 300 1234567",
                state=state,
                tool_call_id="tool-call",
            )

        self.assertFalse(command.update["contact_sharing_declined"])
        self.assertNotIn("Contact sharing: declined", save.call_args.kwargs["notes"] or "")

    def test_rejected_recommendations_accumulate_across_turns(self):
        state = {
            "user_id": "web-session",
            "platform": "web",
            "messages": [],
            "rejected_recommendations": "Project A: too expensive",
        }

        with patch.object(
            tools, "upsert_lead", return_value={"user_id": "web-session"}
        ) as save:
            command = tools.save_lead_info.func(
                rejected_recommendations="Project B: wrong location",
                state=state,
                tool_call_id="tool-call",
            )

        expected = "Project A: too expensive | Project B: wrong location"
        self.assertEqual(command.update["rejected_recommendations"], expected)
        self.assertIn(expected, save.call_args.kwargs["notes"])

    def test_consultant_prompt_carries_preferences_and_respects_contact_refusal(self):
        prompt = build_system_prompt({
            "platform": "web",
            "messages": [],
            "purchase_purpose": "family residence",
            "customer_priorities": "near a school",
            "customer_concerns": "budget",
            "rejected_recommendations": "Project A",
            "contact_sharing_declined": True,
            "retrieval_context": "[source=company_knowledge_base] Verified detail.",
        })

        self.assertIn("purchase purpose: family residence", prompt)
        self.assertIn("customer priorities: near a school", prompt)
        self.assertIn("customer concerns: budget", prompt)
        self.assertIn("rejected recommendations: Project A", prompt)
        self.assertIn("declined to share contact details", prompt)
        self.assertIn("Verified detail.", prompt)
        self.assertNotIn("Required lead details still missing, in order: name, phone", prompt)

    def test_bare_no_to_generic_offer_can_lead_to_optional_specialist_call(self):
        prompt = build_system_prompt({"platform": "web", "messages": []})

        self.assertIn(
            "it is not by itself a rejection of property help or future contact",
            prompt,
        )
        self.assertIn("offer once to request a specialist call", prompt)
        self.assertIn("Then use escalate_to_human", prompt)


if __name__ == "__main__":
    unittest.main()
