import unittest

from langchain_core.messages import HumanMessage

from conversation_layer.system_prompt import (
    build_system_prompt,
    ensure_first_reply_introduction,
)


class FirstReplyIntroductionTests(unittest.TestCase):
    def test_english_greeting_uses_nourdoc_brand(self):
        answer, intro_sent = ensure_first_reply_introduction(
            "Hello! How can I assist today?",
            [HumanMessage(content="hey")],
            False,
        )

        self.assertIn("AI assistant for NourDoc", answer)
        self.assertTrue(intro_sent)

    def test_first_answer_is_prefixed_in_roman_urdu(self):
        answer, intro_sent = ensure_first_reply_introduction(
            "NourDoc can draft structured SOAP notes.",
            [HumanMessage(content="NourDoc kya karta hai?")],
            False,
        )

        self.assertTrue(answer.startswith("Salam, main NourDoc ka AI assistant hoon."))
        self.assertIn("SOAP notes", answer)
        self.assertTrue(intro_sent)

    def test_urdu_greeting_is_in_urdu_script(self):
        answer, intro_sent = ensure_first_reply_introduction(
            "السلام علیکم! میں آپ کی مدد کیسے کر سکتا ہوں؟",
            [HumanMessage(content="سلام")],
            False,
        )

        self.assertIn("NourDoc", answer)
        self.assertIn("اے آئی اسسٹنٹ", answer)
        self.assertTrue(intro_sent)

    def test_existing_nourdoc_introduction_is_not_duplicated(self):
        original_answer = "I'm the AI assistant for NourDoc. Hello!"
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
                "messages": [HumanMessage(content="Tell me about plans")],
                "platform": "web",
                "retrieval_context": "[Plans] Monthly pricing needs approval.",
            }
        )
        self.assertIn("Monthly pricing needs approval.", prompt)
        self.assertIn("Reply language: English", prompt)
        self.assertNotIn("Tanveer Associates", prompt)
        self.assertIn("Never end an iOS", prompt)
        self.assertIn("Do not expose NourDoc", prompt)
        self.assertIn("Do not ask whether the", prompt)
        self.assertIn("prefers cloud or on-premises deployment", prompt)


if __name__ == "__main__":
    unittest.main()
