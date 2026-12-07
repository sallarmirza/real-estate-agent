import unittest

from knowledge_base.company_data import RESIDENTIAL_PROJECTS, get_residential_documents


class ResidentialKnowledgeTests(unittest.TestCase):
    def test_directory_includes_facts_for_each_verified_project(self):
        documents = get_residential_documents()
        all_facts = "\n".join(document.page_content for document in documents)

        for project in RESIDENTIAL_PROJECTS:
            with self.subTest(project=project):
                self.assertIn(project, all_facts)

        self.assertIn("Apollo Towers II amenities include:", all_facts)
        self.assertIn("Casablanca amenities include:", all_facts)
        self.assertIn("Apollo Towers II offers a 40% downpayment", all_facts)
        self.assertIn("The Veranda Residence is located in E-11, Islamabad.", all_facts)
        casablanca_amenities = [
            document.page_content
            for document in documents
            if document.metadata.get("category") == "Casablanca - Detailed Amenities & Features"
        ]
        self.assertIn(
            "CCTV Cameras - Security cameras for round-the-clock surveillance.",
            casablanca_amenities,
        )

    def test_inconsistent_casablanca_unit_mix_is_not_claimed_as_confirmed(self):
        all_facts = "\n".join(
            document.page_content for document in get_residential_documents()
        )

        self.assertIn("conflicting apartment configurations for Casablanca", all_facts)
        self.assertNotIn("Casablanca offers Studio Apartments.", all_facts)
        self.assertNotIn("Casablanca offers 1 and 2 Bedroom Apartments.", all_facts)


if __name__ == "__main__":
    unittest.main()
