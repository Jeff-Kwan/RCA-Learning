import unittest

from rca.agenda import Agenda


class AgendaTests(unittest.TestCase):
    def test_compatible_refresh_keeps_wait_and_deduplicates(self):
        agenda = Agenda()
        key = ("acquired", 1)
        first = agenda.add(key, "acquired", "initial fitting context", .1, revision="fit A")
        second = agenda.add(key, "acquired", "current fitting context", .2, revision="fit B")
        self.assertIs(first, second)
        self.assertEqual(first.last, .1)
        self.assertEqual(first.target, "current fitting context")
        self.assertEqual(len(agenda.entries), 1)
        self.assertEqual(agenda.counts["acquired_created"], 1)

    def test_eligible_acquired_work_is_serviced_during_successful_growth(self):
        agenda = Agenda()
        growth = agenda.add(("primitive", 0), "associative", 0, 0., expected=100.)
        acquired = agenda.add(("acquired", 1), "acquired", "hypothesis", 0.)
        now = 0.
        selected = []
        for root_revision in range(24):
            agenda.add(growth.key, growth.kind, root_revision, now)
            agenda.add(acquired.key, acquired.kind, root_revision, now, revision="stable")
            item = agenda.choose(now)
            selected.append(item.key)
            agenda.finish(item, now, now + .005, gain=1. if item is growth else 0.,
                          status="promising" if item is growth else "exhausted")
            now += .005
        self.assertIn(acquired.key, selected[:12])
        self.assertEqual(selected.count(acquired.key), 1)
        self.assertEqual(growth.target, 23)

    def test_exhaustion_reactivation_and_capacity(self):
        agenda = Agenda(capacity=1)
        first = agenda.add(("language", 1), "acquired", "context A", 0., revision=1)
        agenda.finish(first, .01, .02, status="exhausted")
        for now in (.3, .5):
            agenda.add(first.key, "acquired", "different parent", now, revision=1)
            self.assertIsNone(agenda.choose(now))
        agenda.add(first.key, "acquired", "new evidence", .6, revision=2)
        self.assertIs(agenda.choose(.6), first)
        self.assertIsNone(agenda.add(("language", 2), "acquired", "pending", .7))
        agenda.finish(first, .7, .71, status="invalid")
        self.assertIsNotNone(agenda.add(("language", 2), "acquired", "pending", .72))


if __name__ == "__main__":
    unittest.main()
