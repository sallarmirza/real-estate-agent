import os
import unittest
from unittest.mock import patch

os.environ.setdefault("OPENAI_API_KEY", "unit-test-key")

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage

from conversation_layer.system_prompt import (
    BASE_PROMPT,
    _response_language_from_content,
    additional_info_question_state,
    budget_question_state,
    build_system_prompt,
    call_time_question_state,
)
from knowledge_base import retriever, vector_store
from knowledge_base.company_data import CATEGORIZED_INFO, get_company_documents
from knowledge_base.vector_store import _split_documents
from lead_intelligence.lead_scoring import (
    capture_explicit_tashfeen_lead_details,
    classify_lead,
)
from memory.long_term_memory import update_lead_summary
from reporting.leads_report import summarize_conversation


class _EmptyVectorStore:
    def similarity_search(self, _query, k):
        self.requested_k = k
        return []


class _StaleVectorStore:
    def similarity_search(self, _query, k):
        return [
            Document(
                page_content="NourDoc had a clinical workflow.",
                metadata={
                    "source": "nourdoc_website_content",
                    "category": "C11 Work Permit",
                    "index": 1,
                },
            )
        ]


class TashfeenKnowledgeTests(unittest.TestCase):
    def test_latest_english_message_controls_reply_language(self):
        prompt = build_system_prompt(
            {
                "messages": [
                    HumanMessage(content="Mujhe Canada ke bare mein bata dein."),
                    HumanMessage(
                        content=(
                            "What documents do I need for a Canada study permit?"
                        )
                    ),
                ],
                "platform": "web",
            }
        )

        self.assertEqual(
            _response_language_from_content(
                "And the user is speaking English, so why is the assistant "
                "replying in Roman Urdu? Also ask for additional information."
            ),
            "English",
        )
        self.assertIn("Reply language:\nEnglish", prompt)
        self.assertIn("reply entirely in English", BASE_PROMPT)

    def test_roman_urdu_message_is_detected(self):
        self.assertEqual(
            _response_language_from_content(
                "Mujhe Canada study permit ke bare mein bata dein."
            ),
            "Roman Urdu in Latin script",
        )

    def test_company_data_loads_tashfeen_source_records(self):
        documents = get_company_documents()
        all_facts = "\n".join(document.page_content for document in documents).casefold()

        self.assertEqual(len(documents), 2900)
        self.assertGreaterEqual(len(CATEGORIZED_INFO), 1000)
        self.assertIn("tashfeen immigration solutions", all_facts)
        self.assertNotIn("nourdoc", all_facts)
        self.assertTrue(
            all(
                document.metadata["source"] == "tashfeen_website_content"
                and document.metadata.get("category")
                and document.metadata.get("index")
                and document.metadata.get("url")
                for document in documents
            )
        )

    def test_c11_retrieval_returns_original_source_records(self):
        with patch.object(retriever, "_store", _EmptyVectorStore()):
            results = retriever.retrieve_documents(
                "C11 work permit without a job offer", top_k=10
            )

        self.assertTrue(results)
        self.assertTrue(
            any("C11" in document.page_content for document in results)
        )
        self.assertTrue(
            all(document.metadata["source"] == "tashfeen_website_content" for document in results)
        )

    def test_stale_vector_results_from_previous_source_are_ignored(self):
        with patch.object(retriever, "_store", _StaleVectorStore()):
            results = retriever.retrieve_documents(
                "C11 work permit without a job offer", top_k=10
            )

        self.assertTrue(results)
        self.assertNotIn(
            "NourDoc",
            "\n".join(document.page_content for document in results),
        )

    def test_semantic_chunks_keep_metadata_for_source_record_mapping(self):
        chunks = _split_documents(get_company_documents())
        self.assertTrue(chunks)
        self.assertTrue(
            all(
                chunk.metadata.get("source") == "tashfeen_website_content"
                and "category" in chunk.metadata
                and "index" in chunk.metadata
                and "url" in chunk.metadata
                for chunk in chunks
            )
        )

    def test_reindex_comparison_detects_obsolete_source_records(self):
        current_documents = [
            Document(
                page_content="Tashfeen source fact.",
                metadata={
                    "source": "tashfeen_website_content",
                    "category": "Company",
                    "index": 0,
                },
            )
        ]
        old_document = Document(
            page_content="Old NourDoc fact.",
            metadata={
                "source": "nourdoc_website_content",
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
            patch.object(
                vector_store, "get_company_documents", return_value=current_documents
            ),
            patch.object(
                vector_store, "_split_documents", return_value=current_documents
            ),
        ):
            self.assertEqual(vector_store._index_chunk_differences(store), (1, 1))

    def test_prompt_uses_tashfeen_sources_and_disallows_visa_guarantees(self):
        prompt = build_system_prompt(
            {
                "messages": [],
                "platform": "web",
                "retrieval_context": "[C11 Work Permit] No job offer is required.",
            }
        )

        self.assertIn("Never guarantee a visa", BASE_PROMPT)
        self.assertIn("No job offer is required.", prompt)
        self.assertIn("RETRIEVED KNOWLEDGE BASE RECORDS", prompt)
        self.assertNotIn("NourDoc", prompt)

    def test_prompt_guides_clear_tailored_and_professional_answers(self):
        prompt = build_system_prompt(
            {
                "messages": [HumanMessage(content="What does Express Entry mean?")],
                "platform": "web",
            }
        )

        self.assertIn("Lead with a direct answer", prompt)
        self.assertIn("Tailor explanations to the user's stated destination", prompt)
        self.assertIn("without omitting details needed to answer correctly", prompt)
        self.assertIn("distinguish confirmed information from uncertainty", prompt)

    def test_answer_style_can_be_overridden_by_environment(self):
        with patch.dict(
            os.environ,
            {"ANSWER_STYLE": "Use brief answers in two sentences."},
        ):
            prompt = build_system_prompt(
                {
                    "messages": [HumanMessage(content="What is a study permit?")],
                    "platform": "web",
                }
            )

        self.assertIn(
            "<answer_style>\nUse brief answers in two sentences.\n</answer_style>",
            prompt,
        )
        self.assertIn("override language matching", prompt)

    def test_prompt_qualifies_snapshot_facts_and_avoids_ambiguous_fee_amounts(self):
        prompt = build_system_prompt(
            {
                "messages": [],
                "platform": "web",
                "retrieval_context": "[Fees] A flattened fee table.",
            }
        )

        self.assertIn("October-November 2026", prompt)
        self.assertIn("Do not present it as confirmed current policy", prompt)
        self.assertIn("Never guess fees from flattened or unclear tables", prompt)
        self.assertIn("Never guarantee a visa", prompt)

    def test_completed_intake_does_not_trigger_more_qualification_questions(self):
        prompt = build_system_prompt(
            {
                "messages": [
                    AIMessage(content="What is your preferred calling time?"),
                    HumanMessage(content="Weekdays after 4 pm."),
                    HumanMessage(
                        content="What are your Islamabad office address and hours?"
                    )
                ],
                "platform": "web",
                "user_name": "Ali",
                "user_phone": "+923001234567",
                "destination_country": "Canada",
                "product_interest": "Work permit",
                "preferred_call_time": "Weekdays after 4 pm",
                "budget_range": "CAD 4,000",
                "additional_info": "Applying for a study permit",
                "lead_complete_before_turn": True,
            }
        )

        self.assertIn(
            "The required lead fields and all optional intake steps have "
            "been completed or skipped.",
            prompt,
        )
        self.assertIn(
            "Do not ask any more qualification, budget, calling-time or "
            "additional-details questions.",
            prompt,
        )
        self.assertIn(
            "For immigration-information answers, add one brief, "
            "non-question invitation",
            prompt,
        )

    def test_newly_completed_lead_must_be_asked_for_call_time_first(self):
        prompt = build_system_prompt(
            {
                "messages": [HumanMessage(content="My name is Ali.")],
                "platform": "web",
                "user_name": "Ali",
                "user_phone": "+923001234567",
                "destination_country": "Canada",
                "product_interest": "Work permit",
                "lead_complete_before_turn": False,
            }
        )

        self.assertIn("calling-time question is mandatory for every eligible lead", prompt)
        self.assertIn("Ask it once now", prompt)
        self.assertIn("The user may decline or skip", prompt)

    def test_previously_asked_budget_is_not_repeated_and_call_time_is_requested(self):
        prompt = build_system_prompt(
            {
                "messages": [
                    AIMessage(content="What budget range should I note? You may skip."),
                    HumanMessage(content="I prefer not to share."),
                ],
                "platform": "web",
                "user_name": "Ali",
                "user_phone": "+923001234567",
                "destination_country": "Canada",
                "product_interest": "Work permit",
                "lead_complete_before_turn": False,
            }
        )

        self.assertIn("calling-time question is mandatory for every eligible lead", prompt)
        self.assertIn("Ask it once now", prompt)

    def test_information_question_still_gets_required_call_time_question(self):
        prompt = build_system_prompt(
            {
                "messages": [HumanMessage(content="What is the process?")],
                "platform": "web",
                "user_name": "Ali",
                "user_phone": "+923001234567",
                "destination_country": "Canada",
                "product_interest": "Work permit",
                "lead_complete_before_turn": False,
            }
        )

        self.assertIn("calling-time question is mandatory for every eligible lead", prompt)
        self.assertIn("answer it directly first, then ask this one required calling-time", prompt)

    def test_budget_question_state_tracks_only_the_pending_reply(self):
        self.assertEqual(
            budget_question_state(
                [
                    HumanMessage(content="My application is for Canada."),
                    AIMessage(content="What budget range should I note? You may skip."),
                ]
            ),
            (True, True),
        )
        self.assertEqual(
            budget_question_state(
                [
                    HumanMessage(content="My application is for Canada."),
                    AIMessage(content="What budget range should I note? You may skip."),
                    HumanMessage(content="I prefer not to share."),
                ]
            ),
            (True, False),
        )

    def test_completed_lead_prompts_preferred_call_time_after_budget(self):
        prompt = build_system_prompt(
            {
                "messages": [HumanMessage(content="My budget is CAD 4,000.")],
                "platform": "web",
                "user_name": "Ali",
                "user_phone": "+923001234567",
                "destination_country": "Canada",
                "product_interest": "Study permit",
                "budget_range": "CAD 4,000",
                "lead_complete_before_turn": False,
            }
        )

        self.assertIn("calling-time question is mandatory for every eligible lead", prompt)
        self.assertIn("The user may decline or skip", prompt)

    def test_pending_call_time_is_not_deferred_by_an_information_question(self):
        prompt = build_system_prompt(
            {
                "messages": [
                    HumanMessage(content="What does a post-graduation work permit allow?")
                ],
                "platform": "web",
                "user_name": "Ali",
                "user_phone": "+923001234567",
                "destination_country": "Canada",
                "product_interest": "Study permit",
                "budget_range": "CAD 4,000",
            }
        )

        self.assertIn(
            "answer it directly first, then ask this one required calling-time "
            "question. Do not defer it to a later turn.",
            prompt,
        )

    def test_skipped_budget_is_followed_by_one_call_time_question(self):
        prompt = build_system_prompt(
            {
                "messages": [
                    AIMessage(content="What budget range should I note? You may skip."),
                    HumanMessage(content="I prefer not to share."),
                ],
                "platform": "web",
                "user_name": "Ali",
                "user_phone": "+923001234567",
                "destination_country": "Canada",
                "product_interest": "Study permit",
                "lead_complete_before_turn": True,
            }
        )

        self.assertIn("Ask it once now", prompt)
        self.assertIn("can be skipped", prompt)

    def test_call_time_question_is_not_repeated_after_user_response(self):
        prompt = build_system_prompt(
            {
                "messages": [
                    AIMessage(content="What is your preferred calling time? You can skip."),
                    HumanMessage(content="Weekdays after 4 pm."),
                ],
                "platform": "web",
                "user_name": "Ali",
                "user_phone": "+923001234567",
                "destination_country": "Canada",
                "product_interest": "Study permit",
                "preferred_call_time": "Weekdays after 4 pm",
                "lead_complete_before_turn": True,
            }
        )

        self.assertNotIn(
            "Ask it once now",
            prompt,
        )
        self.assertIn("Ask once for an optional budget range", prompt)

    def test_declined_call_time_is_not_asked_again(self):
        prompt = build_system_prompt(
            {
                "messages": [
                    AIMessage(
                        content=(
                            "What is a good time for our team to call you? "
                            "You may skip."
                        )
                    ),
                    HumanMessage(content="I prefer not to share."),
                ],
                "platform": "web",
                "user_name": "Ali",
                "user_phone": "+923001234567",
                "destination_country": "Canada",
                "product_interest": "Study permit",
                "budget_range": "CAD 4,000",
            }
        )

        self.assertNotIn("Ask it once now", prompt)
        self.assertIn(
            "The required lead fields, budget and calling-time steps are complete",
            prompt,
        )

    def test_call_time_question_state_tracks_pending_reply(self):
        self.assertEqual(
            call_time_question_state(
                [
                    HumanMessage(content="I am ready to proceed."),
                    AIMessage(content="What is your preferred calling time? You can skip."),
                ]
            ),
            (True, True),
        )
        self.assertEqual(
            call_time_question_state(
                [
                    AIMessage(content="What is your preferred calling time? You can skip."),
                    HumanMessage(content="Weekdays after 4 pm."),
                ]
            ),
            (True, False),
        )

    def test_call_time_reply_triggers_one_optional_additional_details_question(self):
        prompt = build_system_prompt(
            {
                "messages": [
                    AIMessage(
                        content=(
                            "What is your preferred calling time? You can skip."
                        )
                    ),
                    HumanMessage(content="Weekdays after 4 pm."),
                ],
                "platform": "web",
                "user_name": "Ali",
                "user_phone": "+923001234567",
                "destination_country": "Canada",
                "product_interest": "Study permit",
                "budget_range": "CAD 4,000",
                "preferred_call_time": "Weekdays after 4 pm",
                "lead_complete_before_turn": True,
            }
        )

        self.assertIn("Ask once whether the user wants to share", prompt)
        self.assertIn("this is optional and can be skipped", prompt)

    def test_additional_info_question_state_tracks_pending_reply(self):
        question = AIMessage(
            content=(
                "Anything else about your case you'd like to share? "
                "This is optional and can be skipped."
            )
        )
        self.assertEqual(additional_info_question_state([question]), (True, True))
        self.assertEqual(
            additional_info_question_state(
                [question, HumanMessage(content="I was refused last year.")]
            ),
            (True, False),
        )


class TashfeenLeadTests(unittest.TestCase):
    def test_explicit_follow_up_captures_only_user_provided_contact_details(self):
        details = capture_explicit_tashfeen_lead_details(
            "I'd like a consultation about a Canada work permit. "
            "My name is Ali from Pakistan. Email: ali@example.com"
        )

        self.assertEqual(details["name"], "Ali")
        self.assertEqual(details["email"], "ali@example.com")
        self.assertEqual(details["country"], "Pakistan")
        self.assertEqual(details["product_interest"], "Work permit")
        self.assertEqual(details["destination_country"], "Canada")
        self.assertTrue(details["callback_requested"])

    def test_visa_interest_captures_route_destination_and_optional_budget(self):
        details = capture_explicit_tashfeen_lead_details(
            "I want a UK visitor visa. My budget is GBP 2,000. "
            "Additional info: I was refused once."
        )

        self.assertEqual(details["destination_country"], "United Kingdom")
        self.assertEqual(details["product_interest"], "UK Visitor visa")
        self.assertEqual(details["budget_range"], "GBP 2,000")
        self.assertEqual(details["additional_info"], "I was refused once")

    def test_destination_is_not_confused_with_applicant_residence(self):
        details = capture_explicit_tashfeen_lead_details(
            "I want a Canada visa from the UK."
        )

        self.assertEqual(details["destination_country"], "Canada")

    def test_contact_details_alone_do_not_create_an_immigration_lead(self):
        self.assertEqual(
            capture_explicit_tashfeen_lead_details("My name is Ali, phone 03001234567"),
            {},
        )

    def test_existing_lead_can_be_updated_when_contact_arrives_later(self):
        details = capture_explicit_tashfeen_lead_details(
            "My name is Muhammad Ali Khan and my phone is +923001234567",
            has_existing_lead=True,
        )

        self.assertEqual(details["name"], "Muhammad Ali Khan")
        self.assertEqual(details["phone"], "+923001234567")

    def test_budget_answer_after_prompt_is_captured_without_repeating_the_label(self):
        details = capture_explicit_tashfeen_lead_details(
            "CAD 4,000",
            has_existing_lead=True,
            awaiting_budget=True,
        )

        self.assertEqual(details["budget_range"], "CAD 4,000")

    def test_budget_decline_is_not_saved_as_a_budget_amount(self):
        details = capture_explicit_tashfeen_lead_details(
            "I'd rather not share",
            has_existing_lead=True,
            awaiting_budget=True,
        )

        self.assertNotIn("budget_range", details)

    def test_budget_question_is_not_mistaken_for_a_budget_answer(self):
        details = capture_explicit_tashfeen_lead_details(
            "What budget range should I plan for?"
        )

        self.assertNotIn("budget_range", details)

    def test_preferred_call_time_is_captured_from_a_direct_answer(self):
        details = capture_explicit_tashfeen_lead_details(
            "Weekdays after 4 pm",
            has_existing_lead=True,
            awaiting_call_time=True,
        )

        self.assertEqual(details["preferred_call_time"], "Weekdays after 4 pm")

    def test_explicit_call_time_is_captured_without_pending_question(self):
        details = capture_explicit_tashfeen_lead_details(
            "Please call me after 6 pm."
        )

        self.assertEqual(details["preferred_call_time"], "6 pm")
        self.assertTrue(details["callback_requested"])

    def test_additional_details_are_captured_after_optional_question(self):
        details = capture_explicit_tashfeen_lead_details(
            "I was refused a visitor visa last year.",
            has_existing_lead=True,
            awaiting_additional_info=True,
        )

        self.assertEqual(
            details["additional_info"],
            "I was refused a visitor visa last year.",
        )

    def test_skipped_additional_details_are_not_saved(self):
        details = capture_explicit_tashfeen_lead_details(
            "Nothing else, thank you.",
            has_existing_lead=True,
            awaiting_additional_info=True,
        )

        self.assertNotIn("additional_info", details)

    def test_lead_save_tool_persists_preferred_call_time(self):
        from conversation_layer.tools import save_lead_info

        with patch(
            "conversation_layer.tools.upsert_lead",
            return_value={"preferred_call_time": "Weekdays after 4 pm"},
        ) as mock_upsert:
            result = save_lead_info.func(
                preferred_call_time="Weekdays after 4 pm",
                state={"user_id": "user-1", "platform": "web", "messages": []},
                tool_call_id="tool-call-1",
            )

        self.assertEqual(
            mock_upsert.call_args.kwargs["preferred_call_time"],
            "Weekdays after 4 pm",
        )
        self.assertEqual(
            result.update["preferred_call_time"],
            "Weekdays after 4 pm",
        )

    def test_lead_save_tool_persists_additional_case_details(self):
        from conversation_layer.tools import save_lead_info

        with patch(
            "conversation_layer.tools.upsert_lead",
            return_value={"additional_info": "Previously refused in 2025"},
        ) as mock_upsert:
            result = save_lead_info.func(
                additional_info="Previously refused in 2025",
                state={
                    "user_id": "user-1",
                    "platform": "web",
                    "product_interest": "Study permit",
                    "messages": [],
                },
                tool_call_id="tool-call-1",
            )

        self.assertEqual(
            mock_upsert.call_args.kwargs["product_interest"],
            "Study permit",
        )
        self.assertEqual(
            mock_upsert.call_args.kwargs["additional_info"],
            "Previously refused in 2025",
        )
        self.assertEqual(
            result.update["additional_info"],
            "Previously refused in 2025",
        )

    def test_lead_requires_name_phone_route_and_destination_but_not_budget(self):
        incomplete = classify_lead(platform="web", name="Ali")
        self.assertIn("phone", incomplete["missing_fields"])
        self.assertIn("visa or immigration type", incomplete["missing_fields"])
        self.assertIn("destination country", incomplete["missing_fields"])
        self.assertNotIn("budget_range", incomplete["missing_fields"])
        self.assertNotIn("expected_usage", incomplete["missing_fields"])

        complete = classify_lead(
            platform="web",
            name="Ali",
            phone="+923001234567",
            destination_country="Canada",
            product_interest="Work permit",
        )
        self.assertEqual(complete["stage"], "qualified")
        self.assertEqual(complete["missing_fields"], [])

    def test_contact_without_visa_type_or_destination_is_not_qualified(self):
        incomplete = classify_lead(
            platform="web",
            name="Ali",
            phone="+923001234567",
        )

        self.assertEqual(incomplete["stage"], "engaged")
        self.assertIn("visa or immigration type", incomplete["missing_fields"])
        self.assertIn("destination country", incomplete["missing_fields"])

    def test_support_request_is_not_treated_as_an_immigration_pathway(self):
        incomplete = classify_lead(
            platform="web",
            name="Ali",
            phone="+923001234567",
            destination_country="Canada",
            product_interest="Support request",
        )

        self.assertEqual(incomplete["stage"], "engaged")
        self.assertIn("visa or immigration type", incomplete["missing_fields"])

    def test_human_escalation_preserves_existing_lead_classification(self):
        from conversation_layer.tools import escalate_to_human

        state = {
            "user_id": "user-1",
            "platform": "web",
            "user_name": "Ali",
            "user_phone": "+923001234567",
            "destination_country": "Canada",
            "product_interest": "Study permit",
            "budget_range": "CAD 4,000",
            "preferred_call_time": "Weekdays after 4 pm",
            "additional_info": "Applying for Fall 2027",
            "messages": [],
        }
        with patch(
            "conversation_layer.tools.upsert_lead",
            return_value={},
        ) as mock_upsert, patch(
            "conversation_layer.tools.mark_handoff",
        ):
            escalate_to_human.func(
                reason="The user asked for a specialist.",
                state=state,
                tool_call_id="tool-call-1",
            )

        saved = mock_upsert.call_args.kwargs
        self.assertEqual(saved["product_interest"], "Study permit")
        self.assertEqual(saved["stage"], "qualified")
        self.assertEqual(saved["score"], 90)


class TashfeenSummaryTests(unittest.TestCase):
    def test_summary_keeps_every_distinct_user_point_as_a_bullet(self):
        response_text = "\n".join(
            (
                "- Interested in a Canadian study permit.",
                "- Asked about the study permit application process.",
                "- Asked which documents are needed.",
                "- Asked about proof-of-funds requirements.",
                "- Prefers the Fall 2027 intake.",
                "- Does not want to use a job-offer route.",
                "- Asked which documents are needed.",
            )
        )
        messages = [
            HumanMessage(content="I want a Canadian work permit without a job offer."),
            AIMessage(content="The user is interested in an unrelated product."),
            HumanMessage(content="Correction: I own a business and want to explore C11."),
        ]

        with patch("langchain_openai.ChatOpenAI") as mock_chat:
            mock_chat.return_value.invoke.return_value.content = response_text
            summary = summarize_conversation(messages)

        bullets = summary.splitlines()
        self.assertEqual(len(bullets), 6)
        self.assertTrue(all(bullet.startswith("- ") for bullet in bullets))
        self.assertIn("Interested in a Canadian study permit.", summary)
        self.assertIn("Asked about the study permit application process.", summary)
        self.assertIn("Asked which documents are needed.", summary)
        prompt = mock_chat.return_value.invoke.call_args.args[0]
        self.assertIn("Correction: I own a business", prompt)
        self.assertNotIn("unrelated product", prompt)

    def test_summary_model_failure_does_not_return_a_replacement_when_disallowed(self):
        with patch("langchain_openai.ChatOpenAI", side_effect=RuntimeError("offline")):
            summary = summarize_conversation(
                [HumanMessage(content="I want to visit Canada.")],
                fallback_on_error=False,
            )

        self.assertIsNone(summary)

    def test_summary_failure_preserves_the_existing_database_summary(self):
        lead = {
            "product_interest": "Visitor visa",
            "summary": "Previously saved conversation summary.",
        }
        with (
            patch("memory.long_term_memory.get_lead", return_value=lead),
            patch("reporting.leads_report.summarize_conversation", return_value=None),
            patch("memory.long_term_memory._get_pool") as mock_pool,
        ):
            summary = update_lead_summary("user-1", "web", [])

        self.assertEqual(summary, lead["summary"])
        mock_pool.assert_not_called()

    def test_summary_fallback_keeps_dashboard_format_when_enabled(self):
        with patch("langchain_openai.ChatOpenAI", side_effect=RuntimeError("offline")):
            summary = summarize_conversation(
                [HumanMessage(content="I want to visit Canada.")],
                fallback_on_error=True,
            )

        self.assertEqual(len(summary.splitlines()), 1)
        self.assertTrue(summary.startswith("- "))
        self.assertIn("I want to visit Canada.", summary)


if __name__ == "__main__":
    unittest.main()
