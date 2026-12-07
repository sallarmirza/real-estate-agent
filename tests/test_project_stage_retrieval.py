import unittest

from conversation_layer.system_prompt import ensure_project_status_names
from knowledge_base.company_data import PROJECTS_BY_STAGE, get_project_stage_documents


class ProjectStageRetrievalTests(unittest.TestCase):
    def test_ongoing_directory_contains_all_named_projects_and_their_facts(self):
        documents = get_project_stage_documents("ongoing")
        facts = "\n".join(document.page_content for document in documents)

        self.assertIn("Eaden Heights is an on-going project", facts)
        self.assertIn("Eaden Heights project page:", facts)
        self.assertIn("Serene Hills is an on-going project", facts)
        self.assertIn("Serene Hills features modern architecture", facts)
        self.assertNotIn("Faisal Town Phase 2 is a planned residential community", facts)

    def test_partial_delivered_answer_gets_every_missing_project_name(self):
        answer = ensure_project_status_names(
            "Over 325 homes delivered and 27+ high-rise projects completed.",
            "Tell me about delivered projects",
        )

        for project in PROJECTS_BY_STAGE["delivered"]:
            with self.subTest(project=project):
                self.assertIn(project, answer)
        self.assertIn("Tanveer Homes offers independent houses/villas", answer)
        self.assertIn("Tanveer Homes project page:", answer)

    def test_partial_ongoing_answer_gets_missing_project_details(self):
        answer = ensure_project_status_names(
            "Eaden Heights is currently ongoing.",
            "Tell me about ongoing projects",
        )

        self.assertIn("Serene Hills", answer)
        self.assertIn("Serene Hills features modern architecture", answer)
        self.assertIn("Serene Hills project page:", answer)

    def test_roman_urdu_missing_project_list_has_localized_heading(self):
        answer = ensure_project_status_names(
            "Kuch completed projects hain.",
            "Delivered projects ke bare mein batao",
        )

        self.assertIn("Mukammal projects ki list:", answer)
        self.assertIn("Apollo Towers I", answer)

    def test_complete_status_answer_is_not_duplicated(self):
        names = PROJECTS_BY_STAGE["ongoing"]
        answer = " and ".join(names)

        self.assertEqual(
            ensure_project_status_names(answer, "Tell me about ongoing projects"),
            answer,
        )

    def test_specific_project_status_does_not_append_unasked_project(self):
        answer = ensure_project_status_names(
            "Yes, Eaden Heights is ongoing.",
            "Is Eaden Heights ongoing?",
        )

        self.assertNotIn("Serene Hills", answer)


if __name__ == "__main__":
    unittest.main()
