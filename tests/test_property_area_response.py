import os
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from conversation_layer.system_prompt import ensure_verified_property_areas
from knowledge_base import company_data
from knowledge_base.company_data import (
    PROPERTY_TYPE_AREAS,
    get_property_type_areas,
)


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

    def test_plot_areas_are_derived_from_rag_source_records(self):
        with patch.dict(
            company_data.CATEGORIZED_INFO,
            {"Communities - DHA": ["DHA is a community offering residential plots."]},
        ):
            areas = get_property_type_areas("plot")
            answer = ensure_verified_property_areas(
                "Got it. Could you tell me which city or area you are considering?",
                "plot",
                "plot",
                None,
            )

        self.assertIn("Faisal Hills", areas)
        self.assertIn("DHA", areas)
        self.assertIn("Faisal Hills", answer)
        self.assertIn("DHA", answer)
        self.assertIn("Which of these areas would you prefer?", answer)
        self.assertNotIn("which city or area", answer.casefold())

    def test_selecting_a_property_type_from_options_sets_pending_field(self):
        from langgraph.checkpoint.memory import MemorySaver

        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "unit-test-key"}),
            patch(
                "memory.short_term_memory.get_checkpointer",
                return_value=MemorySaver(),
            ),
        ):
            from conversation_layer.graph import (
                _compiled_graph,
                _asked_property_fields,
                _capture_pending_answers,
                retrieve_turn_context,
            )

        answer = (
            "1. Residential properties\n"
            "2. Commercial properties\n"
            "3. Plots of land\n"
            "Do any of these options interest you?"
        )
        pending = _asked_property_fields(answer, {})

        self.assertEqual(pending, ["property_type"])
        graph_edges = {
            (edge.source, edge.target)
            for edge in _compiled_graph.get_graph().edges
        }
        self.assertIn(("retrieve_context", "agent"), graph_edges)
        self.assertEqual(
            _capture_pending_answers("plot", pending),
            {"property_type": "plot"},
        )

        area_reply = "Would you consider Faisal Hills?"
        area_pending = _asked_property_fields(
            area_reply,
            {"property_type": "plot"},
        )
        self.assertEqual(area_pending, ["city_or_area"])
        self.assertEqual(
            _capture_pending_answers(
                "yes",
                area_pending,
                {
                    "property_type": "plot",
                    "messages": [AIMessage(content=area_reply)],
                },
            ),
            {"city_or_area": "Faisal Hills"},
        )

        with (
            patch(
                "conversation_layer.graph.retrieve_documents",
                return_value=[],
            ) as retrieve,
            patch(
                "conversation_layer.graph.format_context",
                return_value="No relevant information found in the knowledge base.",
            ),
        ):
            context = retrieve_turn_context({
                "messages": [HumanMessage(content="plot")],
                "property_type": "plot",
            })

        retrieve.assert_called_once_with("plot")
        self.assertIn("No relevant information", context["retrieval_context"])


if __name__ == "__main__":
    unittest.main()
