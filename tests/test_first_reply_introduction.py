import unittest

from langchain_core.messages import HumanMessage

from conversation_layer.system_prompt import (
    build_system_prompt,
    ensure_first_reply_introduction,
)


class FirstReplyIntroductionTests(unittest.TestCase):
    def test_english_greeting_uses_tashfeen_brand(self):
        answer, intro_sent = ensure_first_reply_introduction(
            "Hello! How can I assist today?",
            [HumanMessage(content="hey")],
            False,
        )

        self.assertIn("AI assistant for Tashfeen Immigration Solutions", answer)
        self.assertTrue(intro_sent)

    def test_first_answer_is_prefixed_in_roman_urdu(self):
        answer, intro_sent = ensure_first_reply_introduction(
            "The C11 work permit may be relevant to business owners.",
            [HumanMessage(content="Canada work permit kaise milega?")],
            False,
        )

        self.assertTrue(answer.startswith("Salam, main Tashfeen"))
        self.assertIn("C11 work permit", answer)
        self.assertTrue(intro_sent)

    def test_urdu_greeting_is_in_urdu_script(self):
        answer, intro_sent = ensure_first_reply_introduction(
            "السلام علیکم! میں آپ کی مدد کیسے کر سکتا ہوں؟",
            [HumanMessage(content="سلام")],
            False,
        )

        self.assertIn("تشفیین امیگریشن سلوشنز", answer)
        self.assertIn("اے آئی اسسٹنٹ", answer)
        self.assertTrue(intro_sent)

    def test_existing_tashfeen_introduction_is_not_duplicated(self):
        original_answer = "I'm the AI assistant for Tashfeen Immigration Solutions. Hello!"
        answer, intro_sent = ensure_first_reply_introduction(
            original_answer,
            [HumanMessage(content="hello")],
            False,
        )

        self.assertEqual(answer, original_answer)
        self.assertTrue(intro_sent)

    def test_prompt_contains_current_source_context(self):
        prompt = build_system_prompt(
            {
                "messages": [HumanMessage(content="Tell me about C11")],
                "platform": "web",
                "retrieval_context": "[C11 Work Permit] No job offer is required.",
            }
        )
        self.assertIn("No job offer is required.", prompt)
        self.assertIn("Reply language:\nEnglish", prompt)
        self.assertIn("Never guarantee a visa", prompt)
        self.assertNotIn("NourDoc", prompt)
        self.assertNotIn("clinic/hospital", prompt)


if __name__ == "__main__":
    unittest.main()
