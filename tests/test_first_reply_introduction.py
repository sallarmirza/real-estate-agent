import unittest

from langchain_core.messages import HumanMessage

from conversation_layer.system_prompt import (
    build_system_prompt,
    ensure_first_reply_introduction,
)


class FirstReplyIntroductionTests(unittest.TestCase):
    def test_english_greeting_is_replaced_with_branded_greeting(self):
        answer, intro_sent = ensure_first_reply_introduction(
            "Hello! How can I assist today?",
            [HumanMessage(content="hey")],
            False,
        )

        self.assertIn("AI assistant for Tanveer Associates", answer)
        self.assertNotIn("How can I assist today?", answer)
        self.assertTrue(intro_sent)

    def test_first_property_answer_is_prefixed_in_roman_urdu(self):
        answer, intro_sent = ensure_first_reply_introduction(
            "Apollo Towers II Faisal Town mein hai.",
            [HumanMessage(content="Residential project Faisal Town mein batao")],
            False,
        )

        self.assertTrue(answer.startswith("Salam, main Tanveer Associates ka AI assistant hoon."))
        self.assertIn("Apollo Towers II", answer)
        self.assertTrue(intro_sent)

    def test_urdu_greeting_is_in_urdu_script(self):
        answer, intro_sent = ensure_first_reply_introduction(
            "السلام علیکم! میں آپ کی مدد کیسے کر سکتا ہوں؟",
            [HumanMessage(content="سلام")],
            False,
        )

        self.assertIn("Tanveer Associates", answer)
        self.assertIn("اے آئی اسسٹنٹ", answer)
        self.assertTrue(intro_sent)

    def test_roman_urdu_greeting_is_kept_in_latin_script(self):
        answer, intro_sent = ensure_first_reply_introduction(
            "Hello! How can I assist today?",
            [HumanMessage(content="Assalam o Alaikum")],
            False,
        )

        self.assertIn("Main Tanveer Associates ka AI assistant hoon.", answer)
        self.assertTrue(intro_sent)

    def test_already_introduced_reply_is_not_prefixed_again(self):
        original_answer = "I'm the AI assistant for Tanveer Associates. Hello!"
        answer, intro_sent = ensure_first_reply_introduction(
            original_answer,
            [HumanMessage(content="hello")],
            False,
        )

        self.assertEqual(answer, original_answer)
        self.assertTrue(intro_sent)

    def test_prompt_uses_persisted_intro_state_instead_of_turn_count(self):
        first_reply_prompt = build_system_prompt({
            "messages": [HumanMessage(content="hi")],
            "intro_sent": False,
        })
        later_reply_prompt = build_system_prompt({
            "messages": [HumanMessage(content="hi")],
            "intro_sent": True,
        })

        self.assertIn("You have not introduced yourself", first_reply_prompt)
        self.assertNotIn("You have not introduced yourself", later_reply_prompt)


if __name__ == "__main__":
    unittest.main()
