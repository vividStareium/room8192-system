"""Offline regression coverage for TW identity, purchase, rating and inheritance."""
import unittest
from pathlib import Path
from random import Random
from unittest.mock import patch
import json

from practice_room import core
from practice_room.scoring.attribute_table import attribute_score, load_score_table
from practice_room.tw_data import get_tw_data
from skill_prices import tw_skill_id, tw_skill_key
from skill_scores import score_skills


class TWContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = get_tw_data()
        runtime = Path(__file__).resolve().parents[5]
        cls.jobs = [j for j in json.loads((runtime / 'system-room/state.json').read_bytes())
                    ['panel']['jobs'] if j['group'] == 'FIXED']

    def game(self, job=None):
        from train_jc_joint_v3 import new_game
        job = job or self.jobs[0]
        return new_game(job['seed'], tuple(tuple(slot) for slot in job['deck']))

    def test_every_id_and_cost(self):
        from engine import SKILL_REGISTRY
        skills = self.data.skill_by_id
        for sid in skills:
            self.assertEqual(tw_skill_id(tw_skill_key(sid)), sid)
        costs = {str(sid): r['need_skill_point'] for sid, r in skills.items()
                 if (r['need_skill_point'] or 0) > 0}
        self.assertEqual({key: r['base_pt'] for key, r in SKILL_REGISTRY.items()}, costs)
        self.assertEqual(len(costs), 987)
        self.assertEqual(sum(skills[int(s)]['grade_value'] < 0 for s in costs), 47)
        self.assertEqual(sum(r['need_skill_point'] == 0 for r in skills.values()), 5)
        self.assertEqual(sum(r['need_skill_point'] is None for r in skills.values()), 828)

    def test_legacy_and_numeric_identities(self):
        self.assertEqual(tw_skill_id('Weaving History'), 101331)
        self.assertEqual(tw_skill_id('Weaving History', inherited=True), 901331)
        self.assertEqual(tw_skill_id('U=ma2', inherited=True), 900321)
        self.assertIsNone(tw_skill_id('U=ma2'))
        for alias in ('全心全力', '全身全霊', '200511', 200511):
            self.assertEqual(tw_skill_id(alias), 200511)
        for invalid in (True, 1.5, None, '２００５１１', 'unknown', -2):
            self.assertIsNone(tw_skill_id(invalid))
        self.assertEqual(score_skills(['全心全力', '200511', 'unknown'])['known_subtotal'], 508)

    def test_actual_debit_discounts_prerequisite_and_grade(self):
        g = self.game()
        g.skill_pt = 1000
        g.add_hint(201183, 1)
        g.add_hint(201181, 4)
        g.conditions.add('切れ者')
        rows = {r['name']: r for r in g.skill_shop()}
        self.assertEqual([(rows[str(i)]['hint'], rows[str(i)]['cost'])
                          for i in (201182, 201181, 201183)], [(4,55), (4,60), (1,120)])
        with self.assertRaises(ValueError):
            g.buy_skill('201183')
        self.assertEqual(g.skill_pt, 1000)
        before = g.score()
        for sid in (201182, 201181, 201183):
            g.buy_skill(str(sid))
        self.assertEqual(g.skill_pt, 765)
        self.assertEqual(g.score()-before, 217+262+508)
        with self.assertRaises(ValueError):
            g.buy_skill('201182')
        g.add_hint(200013, 2)
        before = g.score()
        g.buy_skill('200013')
        self.assertEqual((g.skill_pt, g.score()-before), (730, -129))
        for sid in (202141, 10071):
            g.add_hint(sid, 1)
            with self.assertRaises(ValueError):
                g.buy_skill(str(sid))
        self.assertEqual(g.skill_pt, 730)
        g.skill_pt = 0
        with self.assertRaises(ValueError):
            g.buy_skill('900321')

    def test_opening_midrun_and_inherited_purchase(self):
        for job in self.jobs:
            g = self.game(job)
            self.assertEqual(g.turn, 1)
            self.assertEqual(g.inherited_hints, {'U=ma2': 2, '惠福的船歌': 2})
            initial_caps = g._config().values['CAPS']
            self.assertEqual([c-b for c,b in zip(g.stat_caps, initial_caps)], [0,32,48,9,0])
            g.skill_pt = 160
            before = g.score()
            g.buy_skill('900321')
            self.assertEqual((g.skill_pt, g.score()-before), (0, 180))
            self.assertEqual(g.score_breakdown()['unique']['value'], 340)
            g.unique_level_delta += 1
            self.assertEqual(g.score()-before, 180)
            for turn in (31,55):
                g.turn = turn
                g.inherit()
                self.assertIn(str(turn), g.inheritance_log[-1]['title'])

    def test_legacy_inherited_purchase_receipt(self):
        g = self.game()
        g.skill_pt = 160
        before = g.score()
        g.buy_skill('U=ma2')
        self.assertEqual(g.inherited_learned, {'900321'})
        self.assertEqual(g.skills[-1], str(tw_skill_id('U=ma2', inherited=True)))
        self.assertEqual((g.skill_pt, g.score()-before), (0, 180))

    def test_all_panel_values(self):
        for card_id, card in self.data.support_by_id.items():
            for effect in card['ordinary_effects']:
                for lv, expected in effect['value_by_level'].items():
                    self.assertEqual(self.data.panel(card_id, int(lv))[effect['type_id']], expected)

    def test_inheritance_compatibility_effects_and_rng(self):
        from data import LABELS
        from practice_room import inheritance
        game = self.game()
        config = game._config().values
        inputs = config['LEGACIES'], LABELS, game.aptitudes, config['NON_SKILL_FACTORS']

        def roll(initial, **kwargs):
            rng = Random(13)
            effects = list(inheritance.effects(*inputs, initial=initial, rng=rng,
                           affinity=999, chance=self.fail, **kwargs))
            return effects, rng.getstate()

        for initial in (True, False):
            explicit = roll(initial, behavior=inheritance.CURRENT_BEHAVIOR, learned_skills=[])
            for old_args in ({}, {'behavior': None}, {'learned_skills': None},
                             {'behavior': inheritance.CURRENT_BEHAVIOR}, {'learned_skills': iter(())}):
                with self.subTest(initial=initial, old_args=old_args):
                    self.assertEqual(roll(initial, **old_args), explicit)
            self.assertTrue(any(isinstance(e, inheritance.CapGain) for e in explicit[0]))
        known = list(self.data.skill_by_id)
        self.assertNotEqual(roll(False), roll(False, learned_skills=known))
        self.assertEqual(roll(False, learned_skills=iter(known)),
                         roll(False, behavior=inheritance.CURRENT_BEHAVIOR, learned_skills=known))
        rng = Random(13)
        start = rng.getstate()
        self.assertEqual(list(inheritance.effects([], *inputs[1:], initial=False, rng=rng,
                                                  affinity=0, chance=self.fail)), [])
        with self.assertRaisesRegex(ValueError, 'unsupported inheritance'):
            list(inheritance.effects(*inputs, initial=False, rng=rng, affinity=0,
                                     chance=self.fail, behavior='old-estimate'))
        self.assertEqual(rng.getstate(), start)
        self.assertEqual(inheritance.probability('red', 1, 0, {'red': [99]}), 0.01)

    def test_old_shop_and_scoring_arguments(self):
        import engine
        from practice_room import scoring
        from practice_room.skills import catalog
        import skill_scores

        game = self.game()
        game.add_hint(201183, 1)
        with patch.object(catalog, 'quote_shop', wraps=catalog.quote_shop) as spy:
            expected = game.skill_shop()
        kwargs = dict(spy.call_args.kwargs)
        kwargs['registry'] = {'201183': {'base_pt': 1, 'prerequisite': None}}
        self.assertEqual(catalog.quote_shop(**kwargs), expected)
        self.assertEqual(catalog.build_registry({}, skill_id=self.fail, verified_predecessors={},
                                                connected={}), engine.SKILL_REGISTRY)
        with patch.object(scoring, 'score_breakdown', wraps=scoring.score_breakdown) as spy:
            expected = game.score_breakdown()
        args, kwargs = spy.call_args
        kwargs = dict(kwargs)
        del kwargs['internal_stats']
        kwargs.update(score_skills=self.fail, unique_skill_score=self.fail,
                      inherited_fixed_score=self.fail)
        self.assertEqual(scoring.score_breakdown(*args, **kwargs), expected)
        self.assertEqual(attribute_score([1202]*5, [0]*2801), 5*load_score_table()[1202])
        self.assertEqual(scoring.inherited_fixed_score('U=ma2', fixed={'U=ma2'}, prices={},
                         lookup=self.fail, rows=()), (180, ['TW skill_data.grade_value']))
        for level in (1, 3, 6):
            self.assertEqual(skill_scores.unique_skill_score(5, level), 340)
        for scorer in (skill_scores._g15_base_score_skills, skill_scores._evolution_base_score):
            self.assertIs(scorer, skill_scores.score_skills)

    def test_jp_displayed_score_table_and_tail(self):
        table = load_score_table()
        raw = self.data.config['game_mechanics']['rating']['stat_scores']
        for shown in (1199,1200,1201,2000,2500,2501):
            expected = raw[shown] if shown < len(raw) else 2*raw[-1]-raw[-2]
            self.assertEqual(attribute_score([core.internal(shown),0,0,0,0], table), expected)


if __name__ == '__main__':
    unittest.main()
