import os
import unittest
from unittest.mock import patch

os.environ.setdefault("OPENAI_API_KEY", "unit-test-key")

from langchain_core.documents import Document

from conversation_layer.system_prompt import BASE_PROMPT, build_system_prompt
from knowledge_base import retriever, vector_store
from knowledge_base.company_data import CATEGORIZED_INFO, get_company_documents
from knowledge_base.vector_store import _split_documents
from lead_intelligence.lead_scoring import (
    capture_explicit_nourdoc_lead_details,
    classify_lead,
)
from reporting.leads_report import build_compact_lead_summary


class _EmptyVectorStore:
    def similarity_search(self, _query, k):
        self.requested_k = k
        return []


class NourDocKnowledgeTests(unittest.TestCase):
    def test_dashboard_summary_is_one_line_from_lead_fields(self):
        summary = build_compact_lead_summary({
            "clinic_hospital_name": "Amal Alinic",
            "country": "Pakistan",
            "product_interest": "Compliance and security review",
            "expected_usage": "~3,300 processing minutes/month",
            "budget_range": "PKR 9,000,000",
            "preferred_call_time": "Today 6 pm PKT",
        })
        self.assertIn("Amal Alinic", summary)
        self.assertIn("Pakistan", summary)
        self.assertIn("3,300", summary)
        self.assertIn("PKR 9,000,000", summary)
        self.assertNotIn("\n", summary)

    def test_explicit_sales_message_captures_only_user_stated_qualification(self):
        details = capture_explicit_nourdoc_lead_details(
            "My name is Ali. I am from City Care Hospital. "
            "We process 500 consultations per month. "
            "My budget is PKR 100,000. Email: ali@citycare.com"
        )
        self.assertEqual(details["name"], "Ali")
        self.assertIn("City Care Hospital", details["company_name"])
        self.assertIn("500 consultations per month", details["expected_usage"])
        self.assertIn("PKR 100,000", details["budget_range"])
        self.assertEqual(details["email"], "ali@citycare.com")

    def test_ios_availability_question_creates_a_follow_up_sales_intent(self):
        details = capture_explicit_nourdoc_lead_details(
            "Is NourDoc available for iOS?"
        )
        self.assertEqual(details["product_interest"], "iOS availability follow-up")

    def test_compliance_follow_up_captures_region_and_deployment(self):
        details = capture_explicit_nourdoc_lead_details(
            "We need GDPR compliance from Pakistan using on-premises deployment."
        )
        self.assertEqual(details["product_interest"], "Compliance and security review")
        self.assertEqual(details["country"], "Pakistan")
        self.assertIn("premises", details["use_case"].casefold())

    def test_why_use_nourdoc_creates_product_evaluation_lead(self):
        details = capture_explicit_nourdoc_lead_details(
            "Why should I use your service?"
        )
        self.assertEqual(details["product_interest"], "NourDoc product evaluation")

    def test_subscription_plan_query_creates_plan_evaluation_lead(self):
        details = capture_explicit_nourdoc_lead_details(
            "What are the Starter, Growth and Professional plans?"
        )
        self.assertEqual(details["product_interest"], "Subscription plan evaluation")

    def test_company_data_contains_nourdoc_source_topics_not_real_estate_facts(self):
        documents = get_company_documents()
        all_facts = "\n".join(document.page_content for document in documents).casefold()

        self.assertGreater(len(documents), 100)
        self.assertGreaterEqual(len(CATEGORIZED_INFO), 10)
        self.assertIn("nourdoc", all_facts)
        self.assertNotIn("Tanveer Associates", all_facts)
        self.assertNotIn("Faisal Town", all_facts)
        self.assertTrue(all(document.metadata["source"] == "nourdoc_website_content" for document in documents))

    def test_plan_retrieval_keeps_price_approval_qualifiers(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents("Starter Growth Professional monthly pricing", top_k=40)

        content = "\n".join(document.page_content for document in results)
        self.assertIn("PKR 5,817/month", content)
        self.assertIn("PKR 29,085/month", content)
        self.assertIn("PKR 96,950/month", content)
        self.assertIn("subject to commercial approval", content)

    def test_free_trial_query_keeps_proposed_allowance_disclaimer(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents("free trial 30 minutes no credit card", top_k=25)

        content = "\n".join(document.page_content for document in results)
        self.assertIn("proposed and subject to approval", content)
        self.assertIn("no card required", content)

    def test_nourdoc_lead_requires_complete_sales_qualification(self):
        partial = classify_lead(
            platform="web",
            name="Ali",
            company_name="City Clinic",
            expected_usage="500 consultations/month",
        )
        self.assertIn("phone or email", partial["missing_fields"])
        self.assertIn("budget_range", partial["missing_fields"])

        complete = classify_lead(
            platform="web",
            name="Ali",
            email="ali@cityclinic.com",
            company_name="City Clinic",
            expected_usage="500 consultations/month",
            budget_range="PKR 100,000/month",
        )
        self.assertEqual(complete["stage"], "qualified")
        self.assertEqual(complete["missing_fields"], [])

    def test_retrieval_returns_original_facts_with_topic_metadata(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents("TLS 1.3 AES-256 security privacy", top_k=20)

        self.assertTrue(results)
        self.assertTrue(all(document.metadata.get("category") for document in results))
        context = retriever.format_context(results)
        self.assertIn("[Security, Privacy and Responsible AI]", context)
        self.assertIn("TLS 1.3", context)

    def test_company_chunks_preserve_source_metadata_for_rehydration(self):
        documents = get_company_documents()
        chunks = _split_documents(documents)
        self.assertTrue(chunks)
        self.assertTrue(
            all(
                chunk.metadata.get("source") == "nourdoc_website_content"
                and "category" in chunk.metadata
                and "index" in chunk.metadata
                for chunk in chunks
            )
        )

    def test_reindex_comparison_counts_old_real_estate_source_as_obsolete(self):
        current_documents = [
            Document(
                page_content="NourDoc source fact.",
                metadata={
                    "source": "nourdoc_website_content",
                    "category": "Company",
                    "index": 0,
                },
            )
        ]
        old_document = Document(
            page_content="Old real-estate fact.",
            metadata={
                "source": "company_knowledge_base",
                "category": "Old",
                "index": 1,
            },
        )
        store = type(
            "FakeStore",
            (),
            {
                "_collection": type(
                    "Collection",
                    (),
                    {
                        "get": lambda _self, include: {
                            "documents": [old_document.page_content],
                            "metadatas": [old_document.metadata],
                        }
                    },
                )()
            },
        )()

        with (
            patch.object(vector_store, "get_company_documents", return_value=current_documents),
            patch.object(vector_store, "_split_documents", return_value=current_documents),
        ):
            self.assertEqual(vector_store._index_chunk_differences(store), (1, 1))

    def test_prompt_enforces_source_only_answers_without_legacy_property_behavior(self):
        prompt = build_system_prompt(
            {
                "messages": [],
                "platform": "web",
                "retrieval_context": "[Plans] Reference price requires approval.",
            }
        )

        self.assertIn("only from the current retrieved source", BASE_PROMPT)
        self.assertIn("Never convert a proposal or reference price", prompt)
        self.assertIn("Reference price requires approval.", prompt)
        self.assertNotIn("Tanveer Associates", prompt)
        self.assertNotIn("property_type", prompt)


if __name__ == "__main__":
    unittest.main()
