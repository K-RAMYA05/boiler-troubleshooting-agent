import unittest

from boiler_agent.checks import chain_violations
from boiler_agent.data import load

EDGES = load().edges


def answer(chain: str) -> str:
    return f"## Answer\n**Category:** x\n**Source chain:** {chain}\n**Confidence:** low\n"


class ChainViolationTests(unittest.TestCase):
    def test_valid_flue_gas_chain(self):
        a = answer("`equipment/furnace_chamber -> equipment/cyclone_separator_left -> equipment/economizer "
                   "-> equipment/induced_draft_fan` (air_gas)")
        self.assertEqual(chain_violations(a, EDGES), [])

    def test_parallel_cyclones_in_one_segment(self):
        a = answer("equipment/furnace_chamber -> equipment/cyclone_separator_left & "
                   "equipment/cyclone_separator_right -> equipment/economizer")
        self.assertEqual(chain_violations(a, EDGES), [])

    def test_unicode_arrow(self):
        a = answer("equipment/economizer → equipment/induced_draft_fan")
        self.assertEqual(chain_violations(a, EDGES), [])

    def test_backwards_link_is_flagged(self):
        a = answer("equipment/induced_draft_fan -> equipment/furnace_chamber")
        self.assertEqual(chain_violations(a, EDGES),
                         ["equipment/induced_draft_fan -> equipment/furnace_chamber"])

    def test_skipping_a_unit_is_flagged(self):
        a = answer("equipment/steam_drum -> equipment/steam_outlet")
        self.assertEqual(len(chain_violations(a, EDGES)), 1)

    def test_back_edges_count_as_edges(self):
        a = answer("equipment/cyclone_separator_right -> equipment/furnace_lower_hearth")
        self.assertEqual(chain_violations(a, EDGES), [])

    def test_local_or_undetermined_has_nothing_to_check(self):
        self.assertEqual(chain_violations(answer("local to the unit"), EDGES), [])
        self.assertEqual(chain_violations(answer("undetermined"), EDGES), [])
        self.assertEqual(chain_violations("no chain line at all", EDGES), [])


if __name__ == "__main__":
    unittest.main()
