import unittest

from conversation_layer.system_prompt import (
    ensure_first_reply_introduction,
    is_clear_off_topic_message,
    off_topic_redirect,
)
from langchain_core.messages import HumanMessage


class OffTopicGuardTests(unittest.TestCase):
    def test_general_chemistry_question_is_redirected(self):
        message = "and what is chemistry"

        self.assertTrue(is_clear_off_topic_message(message))
        redirect = off_topic_redirect(message)
        if redirect is None:
            self.fail("English chemistry query should receive a redirect.")
        self.assertNotIn("branch of science", redirect)

    def test_construction_material_question_is_not_blocked(self):
        self.assertFalse(
            is_clear_off_topic_message(
                "What is the chemistry of cement for construction?"
            )
        )

    def test_roman_urdu_off_topic_question_gets_roman_urdu_redirect_and_intro(self):
        message = "chemistry kya hai"
        redirect = off_topic_redirect(message)
        if redirect is None:
            self.fail("Roman Urdu chemistry query should receive a redirect.")
        answer, intro_sent = ensure_first_reply_introduction(
            redirect,
            [HumanMessage(content=message)],
            False,
        )

        self.assertIn("Tanveer Associates ka AI assistant", answer)
        self.assertIn("real-estate projects", answer)
        self.assertTrue(intro_sent)


if __name__ == "__main__":
    unittest.main()
