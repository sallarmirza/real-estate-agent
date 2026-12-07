import unittest

from conversation_layer.system_prompt import ensure_verified_property_areas
from knowledge_base.company_data import PROPERTY_TYPE_AREAS


class PropertyAreaResponseTests(unittest.TestCase):
    def test_plot_selection_lists_all_verified_areas_without_claiming_stock(self):
        answer = ensure_verified_property_areas(
            "Thank you for specifying plots.\n"
            "Which area do you prefer?\n"
            "The available area for plots is Faisal Hills.",
            "plots",
            "plot",
            None,
        )

        self.assertIn("Faisal Hills", answer)
        self.assertIn("only plot area confirmed in company data", answer)
        self.assertIn("Current plot availability is not confirmed", answer)
        self.assertNotIn("available area for plots is", answer.casefold())
        self.assertNotIn("which area do you prefer?", answer.casefold())
        self.assertIn("Would you consider Faisal Hills?", answer)

    def test_lists_every_recorded_residential_area(self):
        answer = ensure_verified_property_areas(
            "Which area would you prefer?",
            "residential",
            "residential",
            None,
        )

        for area in PROPERTY_TYPE_AREAS["residential"]:
            with self.subTest(area=area):
                self.assertIn(area, answer)

    def test_does_not_repeat_area_suggestion_for_unrelated_follow_up(self):
        answer = "Tell me about payment plans."

        self.assertEqual(
            ensure_verified_property_areas(
                answer,
                "My budget is 100k",
                "plot",
                None,
            ),
            answer,
        )


if __name__ == "__main__":
    unittest.main()
