import os
import unittest
from unittest.mock import patch

from conversation_layer.system_prompt import (
    classify_user_intent,
    ensure_first_reply_introduction,
    is_clear_off_topic_message,
    off_topic_redirect,
)
from langchain_core.messages import AIMessage, HumanMessage


class OffTopicGuardTests(unittest.TestCase):
    def test_immigration_pathway_queries_are_supported(self):
        for message in (
            "What Canadian immigration pathways are available?",
            "How does Express Entry work?",
            "What should I know about a study permit?",
            "What are your offices in Lahore?",
        ):
            with self.subTest(message=message):
                self.assertFalse(is_clear_off_topic_message(message))
                self.assertEqual(classify_user_intent(message), "tashfeen_support")

    def test_consultation_request_is_classified_separately(self):
        message = "I'd like to book a consultation."
        self.assertFalse(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "tashfeen_consultation")

    def test_short_answer_is_treated_as_contextual_support(self):
        for message in (
            "no",
            "No.",
            "not yet",
            "yes",
            "It's not confirmed yet.",
            "I'm still deciding.",
        ):
            with self.subTest(message=message):
                self.assertFalse(is_clear_off_topic_message(message))
                self.assertEqual(classify_user_intent(message), "tashfeen_support")

    def test_contextual_reply_uses_model_instead_of_off_topic_redirect(self):
        os.environ.setdefault("OPENAI_API_KEY", "unit-test-key")
        with patch("memory.short_term_memory.get_checkpointer", return_value=None):
            from conversation_layer import graph

        model_reply = AIMessage(content="That's okay; you can decide later.")
        state = {
            "messages": [
                AIMessage(
                    content=(
                        "Which program and intake are you targeting?"
                    )
                ),
                HumanMessage(content="It's not confirmed yet."),
            ],
            "platform": "web",
            "intro_sent": True,
            "retrieval_context": "",
        }

        with patch.object(graph, "_llm") as model:
            model.invoke.return_value = model_reply
            result = graph.call_model(state)

        model.invoke.assert_called_once()
        self.assertEqual(
            result["messages"][0].content,
            "That's okay; you can decide later.",
        )

    def test_immigration_refusal_and_guarantee_questions_are_supported(self):
        for message in (
            "Can you guarantee my Canada visa?",
            "My visitor visa was refused; what can I do?",
        ):
            with self.subTest(message=message):
                self.assertFalse(is_clear_off_topic_message(message))
                self.assertEqual(classify_user_intent(message), "tashfeen_support")

    def test_arithmetic_question_is_rejected_as_unrelated(self):
        message = "what is 2+2"
        self.assertTrue(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "unrelated")

    def test_current_affairs_question_is_rejected_as_unrelated(self):
        message = "who is pakistan president"
        self.assertTrue(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "unrelated")

    def test_unrelated_question_gets_localized_redirect(self):
        message = "chemistry kya hai"
        redirect = off_topic_redirect(message)
        self.assertIsNotNone(redirect)
        answer, intro_sent = ensure_first_reply_introduction(
            redirect,
            [HumanMessage(content=message)],
            False,
        )

        self.assertIn("Tashfeen Immigration Solutions ka AI assistant", answer)
        self.assertIn("Canada immigration", answer)
        self.assertTrue(intro_sent)


if __name__ == "__main__":
    unittest.main()
