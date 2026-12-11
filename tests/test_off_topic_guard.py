import unittest

from conversation_layer.system_prompt import (
    classify_user_intent,
    ensure_first_reply_introduction,
    is_clear_off_topic_message,
    off_topic_redirect,
)
from langchain_core.messages import HumanMessage


class OffTopicGuardTests(unittest.TestCase):
    def test_subscription_plan_query_is_nourdoc_sales(self):
        message = "What are the Starter, Growth and Professional plans, with minutes and prices?"
        self.assertFalse(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "nourdoc_sales")

    def test_source_query_forms_are_not_over_blocked(self):
        for message in (
            "What is SOAP documentation?",
            "How does batch processing work?",
            "What does the API integration support?",
            "Tell me more about the platform.",
        ):
            with self.subTest(message=message):
                self.assertFalse(is_clear_off_topic_message(message))
                intent = classify_user_intent(message)
                self.assertIn(intent, {"nourdoc_support", "nourdoc_sales"})

    def test_output_format_question_is_nourdoc_support(self):
        message = "What output formats are supported?"
        self.assertFalse(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "nourdoc_support")

    def test_tagline_follow_up_is_nourdoc_support(self):
        message = "What does its tagline mean?"
        self.assertFalse(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "nourdoc_support")

    def test_why_use_service_is_sales_intent_not_redirect(self):
        message = "why should i use your service"
        self.assertFalse(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "nourdoc_sales")

    def test_arithmetic_question_is_rejected_as_unrelated(self):
        message = "what is 2+2"
        self.assertTrue(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "unrelated")

    def test_current_affairs_question_is_rejected_as_unrelated(self):
        message = "who is pakistan president"
        self.assertTrue(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "unrelated")

    def test_sales_query_is_classified_as_nourdoc_sales(self):
        message = "I want a demo for my 200-bed hospital. My budget is PKR 100,000."
        self.assertFalse(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "nourdoc_sales")

    def test_nourdoc_typo_is_treated_as_brand_support(self):
        message = "what is neudoc"
        self.assertFalse(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "nourdoc_support")

    def test_ios_follow_up_is_treated_as_nourdoc_support(self):
        message = "is it available for ios"
        self.assertFalse(is_clear_off_topic_message(message))
        self.assertEqual(classify_user_intent(message), "nourdoc_support")
    def test_unrelated_chemistry_question_is_redirected(self):
        message = "and what is chemistry"

        self.assertTrue(is_clear_off_topic_message(message))
        redirect = off_topic_redirect(message)
        self.assertIsNotNone(redirect)
        self.assertIn("NourDoc", redirect)

    def test_healthcare_ai_question_is_not_blocked(self):
        self.assertFalse(
            is_clear_off_topic_message(
                "How does NourDoc use clinical language processing?"
            )
        )

    def test_roman_urdu_redirect_uses_nourdoc_brand(self):
        message = "chemistry kya hai"
        redirect = off_topic_redirect(message)
        self.assertIsNotNone(redirect)
        answer, intro_sent = ensure_first_reply_introduction(
            redirect,
            [HumanMessage(content=message)],
            False,
        )

        self.assertIn("NourDoc ka AI assistant", answer)
        self.assertIn("clinical documentation", answer)
        self.assertTrue(intro_sent)


if __name__ == "__main__":
    unittest.main()
