import os
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("OPENAI_API_KEY", "unit-test-key")

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from knowledge_base import retriever
from knowledge_base.company_data import (
    get_company_documents,
    get_project_stage_documents,
    get_residential_documents,
)
from knowledge_base.vector_store import _split_documents
from memory import long_term_memory
from conversation_layer import tools
from conversation_layer.system_prompt import build_system_prompt
from conversation_layer.tools import (
    _contextual_retrieval_request,
    _looks_like_valid_phone,
    _merge_lead_notes,
)
from lead_intelligence.lead_scoring import classify_lead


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


class _CountedCollection:
    def __init__(self, count):
        self._count = count

    def count(self):
        return self._count


class _CountedSemanticVectorStore(_SemanticVectorStore):
    def __init__(self, documents, count):
        super().__init__(documents)
        self._collection = _CountedCollection(count)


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

    def test_roman_urdu_plot_query_matches_the_same_source_records(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            english_results = retriever.retrieve_documents(
                "Faisal Hills plot",
                top_k=1,
            )
            roman_urdu_results = retriever.retrieve_documents(
                "Faisal Hills zameen",
                top_k=1,
            )

        self.assertEqual(
            {
                (document.metadata["category"], document.metadata["index"])
                for document in english_results
            },
            {
                (document.metadata["category"], document.metadata["index"])
                for document in roman_urdu_results
            },
        )

    def test_size_and_budget_expressions_are_normalized(self):
        self.assertEqual(
            retriever._extract_sizes("5 marla house and 2-bedroom apartment"),
            ((5.0, "marla"), (2.0, "bedroom")),
        )
        self.assertEqual(
            retriever._extract_sizes("paanch marla ka ghar"),
            ((5.0, "marla"),),
        )
        self.assertEqual(
            retriever._extract_budget_range("budget under 2 crore"),
            (0.0, 20_000_000.0),
        )
        self.assertEqual(
            retriever._extract_budget_range("5 lakh to 2 crore"),
            (500_000.0, 20_000_000.0),
        )
        self.assertEqual(
            retriever._extract_budget_range("2-3 crore"),
            (20_000_000.0, 30_000_000.0),
        )
        self.assertEqual(
            retriever._extract_budget_range("Rs 20,000,000"),
            (20_000_000.0, 20_000_000.0),
        )
        self.assertIsNone(
            retriever._extract_budget_range(
                "Apollo Towers II offers 40% downpayment."
            )
        )
        self.assertEqual(
            retriever._analyze_query(
                "Is se sasti property installment par dikhao"
            ).normalized_query,
            "is se cheaper property installment par dikhao",
        )

    def test_budget_or_size_is_not_matched_without_source_evidence(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            budget_results = retriever.retrieve_documents("under 2 crore", top_k=1)
            size_results = retriever.retrieve_documents(
                "5 marla plot in Faisal Hills",
                top_k=1,
            )

        self.assertEqual(budget_results, [])
        self.assertEqual(size_results, [])

    def test_budget_without_price_is_not_a_budget_match(self):
        unknown_price_record = Document(
            page_content="A verified residential project in E-11.",
            metadata={"source": "company_knowledge_base", "category": "On-Going Projects", "index": 0},
        )

        self.assertFalse(
            retriever._document_matches_budget(
                unknown_price_record,
                (0.0, 20_000_000.0),
                has_other_constraints=True,
            )
        )

        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "residential property in E-11 under 2 crore",
                top_k=1,
            )

        self.assertTrue(results)
        self.assertTrue(
            all(
                document.metadata.get("retrieval_price_status") == "not_available"
                and document.metadata.get("budget_match") is False
                for document in results
            )
        )

    def test_residential_e11_results_require_verified_residential_area_records(self):
        residential_keys = {
            retriever._record_key(document)
            for document in get_residential_documents()
        }

        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "residential property in E-11",
                top_k=1,
            )

        self.assertTrue(results)
        self.assertTrue(
            all(
                retriever._record_key(document) in residential_keys
                and not retriever._is_general_company_record(document)
                and retriever._residential_record_matches_area(
                    document,
                    ("E-11",),
                    residential_keys,
                    {
                        "residential": retriever.get_property_type_areas(
                            "residential"
                        )
                    },
                    retriever._known_area_project_map(),
                )
                for document in results
            )
        )
        self.assertNotIn(
            "Miusam Construction (Subsidiary)",
            {document.metadata.get("category") for document in results},
        )
        misleading_stage_record = next(
            document
            for document in get_company_documents()
            if document.metadata.get("category") == "In-Finishing Phase Projects"
            and document.metadata.get("index") == 7
        )
        self.assertFalse(
            retriever._document_matches_area(
                misleading_stage_record,
                ("E-11",),
                retriever._known_area_project_map(),
            )
        )
        self.assertNotIn(
            retriever._record_key(misleading_stage_record),
            {retriever._record_key(document) for document in results},
        )

    def test_commercial_e11_query_uses_project_facts_not_office_addresses(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "commercial property in E-11",
                top_k=1,
            )

        self.assertTrue(results)
        self.assertTrue(
            all(
                retriever._document_project_names(document)
                and retriever._contains_alias(
                    retriever._normalized_source_text(document),
                    retriever._PROPERTY_TYPE_ALIASES["commercial"]["commercial"],
                )
                for document in results
            )
        )
        self.assertNotIn(
            "Contact Information",
            {document.metadata.get("category") for document in results},
        )

    def test_semantic_chunk_is_rehydrated_to_its_complete_source_record(self):
        source_document = max(
            get_company_documents(),
            key=lambda document: len(document.page_content),
        )
        actual_chunks = _split_documents([source_document])
        self.assertEqual(
            retriever._record_key(actual_chunks[0]),
            retriever._record_key(source_document),
        )

        chunk_metadata = dict(actual_chunks[0].metadata)
        chunk_metadata["index"] = str(chunk_metadata["index"])
        semantic_chunk = Document(
            page_content=source_document.page_content[:50],
            metadata=chunk_metadata,
        )
        self.assertLess(len(semantic_chunk.page_content), len(source_document.page_content))

        with patch.object(
            retriever,
            "_store",
            _SemanticVectorStore([semantic_chunk]),
        ):
            results = retriever.retrieve_documents(
                "unindexed semantic retrieval probe",
                top_k=1,
            )

        rehydrated = [
            document
            for document in results
            if retriever._record_key(document)
            == retriever._record_key(source_document)
        ]
        self.assertEqual(len(rehydrated), 1)
        self.assertEqual(rehydrated[0].page_content, source_document.page_content)

    def test_roman_urdu_residential_query_matches_english_e11_results(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            english_results = retriever.retrieve_documents(
                "residential property in E-11",
                top_k=1,
            )
            roman_urdu_results = retriever.retrieve_documents(
                "E-11 me rehaishi",
                top_k=1,
            )

        self.assertEqual(
            {retriever._record_key(document) for document in english_results},
            {retriever._record_key(document) for document in roman_urdu_results},
        )

    def test_city_and_area_constraints_both_apply(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "Islamabad E-11",
                top_k=1,
            )

        self.assertTrue(results)
        area_projects = retriever._known_area_project_map()
        area_cities = retriever._known_area_city_map()
        self.assertTrue(
            all(
                retriever._document_matches_area(
                    document,
                    ("E-11",),
                    area_projects,
                )
                and retriever._document_matches_city(
                    document,
                    ("Islamabad",),
                    area_cities,
                    area_projects,
                )
                for document in results
            )
        )

    def test_complete_project_detail_lookup_returns_all_source_facts(self):
        source_matches = [
            document
            for document in get_company_documents()
            if retriever._name_matches(
                "Apollo Towers II",
                retriever._normalized_source_text(document),
            )
        ]
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "Apollo Towers II amenities",
                top_k=1,
            )

        self.assertEqual(
            {retriever._record_key(document) for document in results},
            {retriever._record_key(document) for document in source_matches},
        )
        combined = "\n".join(document.page_content for document in results)
        self.assertIn("Swimming Pool", combined)
        self.assertIn("Rooftop Garden", combined)
        self.assertIn("Mosque", combined)

    def test_alternative_lookup_uses_saved_filters_and_excludes_rejections(self):
        query, excluded_projects, excluded_areas = _contextual_retrieval_request(
            "Is se sasti property dikhao",
            {
                "property_type": "residential",
                "city_or_area": "E-11, Islamabad",
                "budget_range": "up to 2 crore",
                "property_size": "5 marla",
                "rejected_recommendations": "Eaden Heights: too expensive",
            },
        )

        self.assertIn("residential", query)
        self.assertIn("E-11, Islamabad", query)
        self.assertIn("up to 2 crore", query)
        self.assertIn("5 marla", query)
        self.assertEqual(excluded_projects, ("Eaden Heights",))
        self.assertEqual(excluded_areas, ())

    def test_new_area_request_does_not_reapply_the_old_location(self):
        query, _, _ = _contextual_retrieval_request(
            "Do you have something in Faisal Town?",
            {
                "property_type": "residential",
                "city_or_area": "E-11, Islamabad",
            },
        )

        self.assertIn("Faisal Town", query)
        self.assertNotIn("E-11", query)

    def test_location_objection_broadens_search_and_excludes_rejected_area(self):
        query, excluded_projects, excluded_areas = _contextual_retrieval_request(
            "I don't like this area",
            {
                "property_type": "residential",
                "city_or_area": "E-11, Islamabad",
            },
        )

        self.assertIn("residential", query)
        self.assertNotIn("E-11", query)
        self.assertIn("E-11", excluded_areas)
        self.assertEqual(excluded_projects, ())

    def test_rejected_project_is_excluded_from_the_follow_up_retrieval(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "Eaden Heights residential",
                exclude_projects=("Eaden Heights",),
            )

        self.assertEqual(results, [])

    def test_area_rejection_returns_other_verified_residential_records(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "residential property",
                exclude_areas=("E-11",),
            )

        self.assertTrue(results)
        self.assertTrue(
            all(
                retriever._record_key(document)
                in {
                    retriever._record_key(source)
                    for source in get_residential_documents()
                }
                for document in results
            )
        )
        self.assertTrue(
            all(
                not retriever._document_matches_area(
                    document,
                    ("E-11",),
                    retriever._known_area_project_map(),
                )
                for document in results
            )
        )

    def test_known_area_with_no_matching_property_type_returns_no_records(self):
        property_types = ("residential", "commercial", "plot")
        known_areas = {
            area
            for property_type in property_types
            for area in retriever.get_property_type_areas(property_type)
        }
        mismatch = next(
            (
                (property_type, area)
                for property_type in property_types
                for area in sorted(known_areas)
                if area not in retriever.get_property_type_areas(property_type)
            ),
            None,
        )
        self.assertIsNotNone(mismatch, "Source data must contain an unavailable type/area pair.")
        property_type, area = mismatch

        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                f"{property_type} property in {area}"
            )

        self.assertEqual(results, [])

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
        self.assertTrue(
            all(
                re.search(r"\bplots?\b|\bland\b", document.page_content, re.IGNORECASE)
                for document in results
            )
        )

    def test_area_and_property_query_does_not_return_other_property_types(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents("Faisal Town plot", top_k=1)

        self.assertEqual(results, [])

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
            if (
                re.search(
                    r"(?<!\w)e-11(?:/\d+)?(?!\w)",
                    document.page_content + " " + str(document.metadata),
                    re.IGNORECASE,
                )
                and "islamabad"
                in (document.page_content + " " + str(document.metadata)).casefold()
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

    def test_specific_residential_type_does_not_expand_to_all_residential_records(self):
        residential_keys = {
            retriever._record_key(document)
            for document in get_residential_documents()
        }
        source_matches = [
            document
            for document in get_company_documents()
            if re.search(r"\bapartments?\b|\bflats?\b", document.page_content, re.I)
            and document.metadata.get("category") != "Lead Qualification Questions"
            and retriever._record_key(document) in residential_keys
        ]

        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "residential apartments",
                top_k=1,
            )

        self.assertTrue(source_matches)
        self.assertEqual(
            {
                (document.metadata["category"], document.metadata["index"])
                for document in source_matches
            },
            {
                (document.metadata["category"], document.metadata["index"])
                for document in results
            },
        )

    def test_stage_query_applies_location_filter_to_stage_records(self):
        area_cities = retriever._known_area_city_map()
        area_projects = retriever._known_area_project_map()
        source_matches = [
            document
            for document in get_project_stage_documents("ongoing")
            if retriever._document_matches_city(
                document,
                ("Islamabad",),
                area_cities,
                area_projects,
            )
        ]
        store = _EmptyVectorStore()

        with patch.object(retriever, "_store", store):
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
        self.assertEqual(store.query, "ongoing projects in islamabad")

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

    def test_semantic_search_uses_index_size_to_avoid_top_k_omissions(self):
        semantic_document = Document(
            page_content="A matching semantic result.",
            metadata={"source": "indexed_document"},
        )
        store = _CountedSemanticVectorStore([semantic_document], count=23)

        with patch.object(retriever, "_store", store):
            results = retriever.retrieve_documents("unindexed phrase", top_k=2)

        self.assertEqual(results, [semantic_document])
        self.assertEqual(store.search_kwargs, {"k": 23})

    def test_unmapped_company_chunks_are_not_returned_incomplete(self):
        chunk = Document(
            page_content="An incomplete company source fragment.",
            metadata={
                "source": "company_knowledge_base",
                "category": "Unknown source category",
                "index": "999",
            },
        )

        self.assertEqual(
            retriever._source_records_for_chunk(
                chunk,
                {
                    retriever._record_key(document): document
                    for document in get_company_documents()
                },
                get_company_documents(),
            ),
            [],
        )

    def test_retrieval_logs_query_filters_and_redacts_contact_details(self):
        query = "E-11 residential; call +92 300 1234567 or test@example.com"
        with (
            patch.object(retriever, "_store", _EmptyVectorStore()),
            self.assertLogs("knowledge_base.retriever", level="DEBUG") as logs,
        ):
            retriever.retrieve_documents(query, top_k=1)

        diagnostic = "\n".join(logs.output)
        self.assertIn("E-11 residential", diagnostic)
        self.assertIn("exact_found=", diagnostic)
        self.assertIn("semantic_found=", diagnostic)
        self.assertIn("property_types=", diagnostic)
        self.assertIn("[redacted phone]", diagnostic)
        self.assertIn("[redacted email]", diagnostic)
        self.assertNotIn("+92 300 1234567", diagnostic)
        self.assertNotIn("test@example.com", diagnostic)

    def test_semantic_results_merge_with_exact_matches_and_stay_project_scoped(self):
        project_document = Document(
            page_content="Eaden Heights includes premium amenities.",
            metadata={"source": "indexed_document"},
        )
        unrelated_document = Document(
            page_content="Serene Hills includes premium amenities.",
            metadata={"source": "indexed_document"},
        )
        store = _SemanticVectorStore([project_document, unrelated_document])

        with patch.object(retriever, "_store", store):
            results = retriever.retrieve_documents(
                "Eaden Heights facilities",
                top_k=2,
            )

        self.assertIn(project_document, results)
        self.assertTrue(
            all(
                "eaden heights"
                in (document.page_content + str(document.metadata)).casefold()
                for document in results
            )
        )

    def test_semantic_fallback_does_not_match_another_area_or_property_type(self):
        wrong_area_document = Document(
            page_content="Faisal Hills offers plots.",
            metadata={"source": "indexed_document"},
        )
        wrong_type_document = Document(
            page_content="Faisal Town offers residential homes.",
            metadata={"source": "indexed_document"},
        )
        store = _SemanticVectorStore([wrong_area_document, wrong_type_document])

        with patch.object(retriever, "_store", store):
            results = retriever.retrieve_documents("Faisal Town plot", top_k=2)

        self.assertEqual(results, [])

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

    def test_lead_classification_only_requires_contact_after_callback_opt_in(self):
        inquiry = {
            "platform": "web",
            "property_type": "plot",
            "city_or_area": "Faisal Hills",
            "buying_selling_requirement": "buying",
            "purchase_purpose": "investment",
            "budget_range": "PKR 1 crore",
            "financing_method": "cash",
        }

        no_callback = classify_lead(**inquiry)
        callback_without_contact = classify_lead(
            **inquiry,
            callback_requested=True,
        )
        callback_with_contact = classify_lead(
            **inquiry,
            name="Ali",
            phone="+92 300 1234567",
            callback_requested=True,
        )

        self.assertEqual(no_callback["stage"], "qualified")
        self.assertEqual(no_callback["missing_fields"], [])
        self.assertEqual(
            callback_without_contact["missing_fields"],
            ["name", "phone"],
        )
        self.assertEqual(
            callback_with_contact["missing_fields"],
            ["preferred_call_time"],
        )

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

    def test_lead_tool_saves_inquiry_without_forcing_callback_contact_details(self):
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
        self.assertNotIn("name and phone", status)
        self.assertNotIn("preferred_call_time", status)
        self.assertNotIn("Lead saved.", status)
        self.assertIn("Property size: 5 Marla", save.call_args.kwargs["notes"])
        self.assertEqual(command.update["property_size"], "5 Marla")

    def test_graph_passes_rag_context_to_model_and_executes_crm_tool_call(self):
        from langgraph.checkpoint.memory import MemorySaver
        with patch(
            "memory.short_term_memory.get_checkpointer",
            return_value=MemorySaver(),
        ):
            from conversation_layer import graph

        class _ToolCallingModel:
            def __init__(self):
                self.calls = []

            def invoke(self, messages):
                self.calls.append(messages)
                if len(self.calls) == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "save_lead_info",
                                "args": {
                                    "property_type": "plot",
                                    "city_or_area": "Faisal Hills",
                                    "buying_selling_requirement": "buying",
                                },
                                "id": "save-inquiry",
                                "type": "tool_call",
                            }
                        ],
                    )
                return AIMessage(content="Your inquiry has been saved.")

        model = _ToolCallingModel()
        source = Document(
            page_content="Faisal Hills is the only plot area confirmed in company data.",
            metadata={
                "source": "company_knowledge_base",
                "category": "Communities - Faisal Hills",
                "index": 1,
            },
        )
        with (
            patch.object(graph, "get_checkpointer", return_value=MemorySaver()),
            patch.object(graph, "_llm", model),
            patch.object(graph, "retrieve_documents", return_value=[source]),
            patch.object(tools, "upsert_lead", return_value={"user_id": "web-session"}) as save,
        ):
            compiled = graph._build_graph()
            result = compiled.invoke(
                {
                    "messages": [HumanMessage(content="I want to buy a plot in Faisal Hills.")],
                    "platform": "web",
                    "user_id": "web-session",
                    "property_type": "plot",
                    "city_or_area": "Faisal Hills",
                },
                config={"configurable": {"thread_id": "rag-crm-graph-test"}},
            )

        self.assertIn(source.page_content, model.calls[0][0].content)
        self.assertIn("source=company_knowledge_base", model.calls[0][0].content)
        self.assertEqual(len(model.calls), 2)
        save.assert_called_once()
        self.assertTrue(
            result["messages"][-1].content.endswith("Your inquiry has been saved.")
        )
        self.assertTrue(
            any(getattr(message, "type", None) == "tool" for message in result["messages"])
        )

    def test_run_turn_fallback_saves_inquiry_but_skips_duplicate_tool_save(self):
        from langgraph.checkpoint.memory import MemorySaver
        with patch(
            "memory.short_term_memory.get_checkpointer",
            return_value=MemorySaver(),
        ):
            from conversation_layer import graph

        original_compiled_graph = graph._compiled_graph
        self.addCleanup(
            setattr,
            graph,
            "_compiled_graph",
            original_compiled_graph,
        )

        class _FakeGraph:
            def __init__(self, tool_called):
                self.tool_called = tool_called
                self.state = {}
                self.reads = 0

            def get_state(self, config):
                self.last_config = config
                self.reads += 1
                return SimpleNamespace(
                    values={} if self.reads == 1 else self.state
                )

            def invoke(self, input_state, config):
                self.last_config = config
                self.state = dict(input_state)
                messages = list(input_state["messages"])
                if self.tool_called:
                    messages.append(
                        AIMessage(
                            content="",
                            tool_calls=[
                                {
                                    "name": "save_lead_info",
                                    "args": {},
                                    "id": "already-saved",
                                    "type": "tool_call",
                                }
                            ],
                        )
                    )
                messages.append(AIMessage(content="I found verified options."))
                self.state["messages"] = messages
                return self.state

            def update_state(self, config, updates):
                self.last_config = config
                self.state.update(updates)

        with (
            patch.object(graph, "get_lead", return_value={}),
            patch.object(graph, "build_thread_id", return_value="thread"),
            patch.object(graph, "increment_message_count"),
            patch.object(graph, "update_lead_summary"),
            patch.object(graph, "upsert_lead", return_value={"user_id": "web-session"}) as save,
        ):
            graph._compiled_graph = _FakeGraph(tool_called=False)
            answer = graph.run_turn(
                "I want to buy a plot in Faisal Hills.",
                platform="web",
                user_id="web-session",
            )

            self.assertIn("verified options", answer)
            save.assert_called_once()
            self.assertEqual(save.call_args.kwargs["property_type"], "plot")
            self.assertEqual(save.call_args.kwargs["city_or_area"], "Faisal Hills")

            graph._compiled_graph = _FakeGraph(tool_called=True)
            save.reset_mock()
            graph.run_turn(
                "I want to buy a plot in Faisal Hills.",
                platform="web",
                user_id="web-session",
            )
            save.assert_not_called()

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

    def test_greeting_does_not_trigger_lead_qualification(self):
        prompt = build_system_prompt({
            "platform": "web",
            "messages": [HumanMessage(content="Hello")],
        })

        self.assertNotIn("Relevant inquiry details still missing", prompt)
        self.assertNotIn("name, phone", prompt)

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
