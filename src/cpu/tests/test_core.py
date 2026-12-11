import unittest
import numpy as np
from neuroforge_ps.ir import Expr,Program,c,x,add,mul,op,neg,parse_expr,one_step,probe_behavior,numerical_distinct
from neuroforge_ps.references import refs,oracle,numerical_parity_tests
from neuroforge_ps.generate import generate_unique,seed_programs,mutate
from neuroforge_ps.benchmark import run_trial,score_on_block
from neuroforge_ps.demo import DEV_BLOCK,HOLDOUT_BLOCK

class TestIR(unittest.TestCase):
    def test_known_parity(self):self.assertEqual(numerical_parity_tests(),180)
    def test_commutativity(self):
        self.assertEqual(add(x('g'),x('m')).key(),add(x('m'),x('g')).key())
        self.assertEqual(mul(x('g'),x('m')).key(),mul(x('m'),x('g')).key())
    def test_neutral_elements(self):
        self.assertEqual(add(x('g'),c(0)),x('g'))
        self.assertEqual(mul(x('g'),c(1)),x('g'))
        self.assertEqual(mul(x('g'),c(0)),c(0))
    def test_double_neg(self):self.assertEqual(neg(neg(x('g'))),x('g'))
    def test_double_sign(self):self.assertEqual(op('sign',op('sign',x('g'))),op('sign',x('g')))
    def test_add_duplicate(self):self.assertEqual(add(x('g'),x('g')),mul(c(2),x('g')))
    def test_const_fold(self):self.assertEqual(add(c(1),c(2)),c(3))
    def test_roundtrip(self):
        for p in seed_programs().values():
            self.assertEqual(p.digest(),Program.from_data(p.data()).digest())
    def test_parser_rejects_unknown(self):
        with self.assertRaises(ValueError):parse_expr({'op':'eval','args':[]})
    def test_parser_rejects_nonfinite(self):
        with self.assertRaises(ValueError):parse_expr({'op':'const','value':float('nan')})
    def test_parser_rejects_string_constant(self):
        with self.assertRaises(ValueError):parse_expr({'op':'const','value':'1'})
    def test_parser_rejects_bogus_input(self):
        with self.assertRaises(ValueError):parse_expr({'op':'input','value':'__builtins__'})
    def test_parser_rejects_excess_depth(self):
        e={'op':'input','value':'g'}
        for _ in range(15):e={'op':'sign','args':[e]}
        with self.assertRaises(ValueError):parse_expr(e)
    def test_parser_rejects_excess_nodes(self):
        e={'op':'add','args':[{'op':'input','value':'g'} for _ in range(97)]}
        with self.assertRaises(ValueError):parse_expr(e)
    def test_program_rejects_state_cycle(self):
        with self.assertRaises(ValueError):Program(x('m_new'),x('v'),x('g'))
    def test_program_rejects_missing_fields(self):
        with self.assertRaises(ValueError):Program.from_data({'m_next':x('g').data()})
    def test_program_digest_stable(self):
        self.assertEqual(refs()['sgd'].digest(),refs()['sgd'].digest())
        self.assertNotEqual(refs()['sgd'].digest(),refs()['signsgd'].digest())
    def test_bad_shapes(self):
        with self.assertRaises(ValueError):one_step(refs()['sgd'],np.zeros(2),np.zeros(3),np.zeros(2),np.zeros(2),.01)
    def test_numerical_probe(self):
        self.assertTrue(numerical_distinct(refs()['sgd'],refs()['lion']))
        self.assertFalse(numerical_distinct(refs()['sgd'],refs()['sgd']))
    def test_negative_lr(self):
        with self.assertRaises(ValueError):one_step(refs()['sgd'],np.zeros(2),np.zeros(2),np.zeros(2),np.zeros(2),-1)
    def test_nonfinite_transition(self):
        wild=Program(x('m'),x('v'),op('div_abs',c(1),c(0)))
        # Safe division returns finite (bounded by 1e8), but p step can be large.
        p,m,v,d=one_step(wild,np.zeros(2),np.zeros(2),np.zeros(2),np.zeros(2),.01)
        self.assertTrue(np.all(np.isfinite(p)))

class TestGenerationAndBenchmark(unittest.TestCase):
    def test_generation_reproducible(self):
        a,ia=generate_unique(seed=123,count=12)
        b,ib=generate_unique(seed=123,count=12)
        self.assertEqual([p.digest() for p in a],[p.digest() for p in b])
        self.assertEqual(ia,ib)
    def test_generated_distinct(self):
        a,_=generate_unique(seed=133,count=16)
        self.assertEqual(len({p.digest() for p in a}),16)
        known={p.digest() for p in seed_programs().values()}
        self.assertFalse(any(p.digest() in known for p in a))
    def test_task_reproducible(self):
        for family in ('quadratic','logistic'):
            a=run_trial(refs()['sgd'],family,1101,steps=15)
            b=run_trial(refs()['sgd'],family,1101,steps=15)
            self.assertEqual(a,b)
    def test_holdout_separate(self):self.assertTrue(set(DEV_BLOCK).isdisjoint(HOLDOUT_BLOCK))
    def test_score_is_not_accuracy(self):
        a=run_trial(refs()['lion'],'quadratic',1101,steps=25)
        self.assertIn('q',a)
        self.assertNotIn('accuracy',a)
    def test_bad_task(self):
        with self.assertRaises(ValueError):run_trial(refs()['sgd'],'not_a_task',101)

if __name__=='__main__':unittest.main()

class TestDeadStateElimination(unittest.TestCase):
    def test_dead_momentum_canonicalized(self):
        from neuroforge_ps.ir import Program,c,x
        self.assertEqual(Program(c(.5),x('v'),x('g')).digest(),refs()['sgd'].digest())
    def test_live_momentum_retained(self):
        from neuroforge_ps.ir import Program,c,x
        self.assertNotEqual(Program(c(.5),x('v'),x('m')).digest(),Program(x('m'),x('v'),x('m')).digest())
    def test_transitive_live_state(self):
        from neuroforge_ps.ir import Program,c,x
        p=Program(c(.5),x('m'),x('v_new'))
        self.assertEqual(p.m_next,c(.5))

class TestAdditionalSafety(unittest.TestCase):
    def test_unhashable_input_rejected_as_valueerror(self):
        with self.assertRaises(ValueError):parse_expr({'op':'input','value':[]})
    def test_boolean_constant_rejected(self):
        with self.assertRaises(ValueError):parse_expr({'op':'const','value':True})
    def test_excessive_constant_rejected(self):
        with self.assertRaises(ValueError):parse_expr({'op':'const','value':1e90})
    def test_neural_zero_vector_rejected(self):
        with self.assertRaises(ValueError):one_step(refs()['sgd'],np.zeros(0),np.zeros(0),np.zeros(0),np.zeros(0),.03)
    def test_zero_gradient_reference_parity(self):
        for name,program in refs().items():
            z=np.zeros(4)
            got=one_step(program,z,z,z,z,.03)
            want=oracle(name,z,z,z,z,.03)
            for a,b in zip(got,want):np.testing.assert_allclose(a,b)
    def test_expr_value_equivalence_under_canonical_add(self):
        from neuroforge_ps.ir import ev
        env={name:np.array([.1,-.2,.3]) for name in ('g','m','v','p','m_new','v_new')}
        a=add(x('g'),c(2),x('m'),c(1))
        b=add(x('m'),c(3),x('g'))
        self.assertEqual(a.key(),b.key())
        np.testing.assert_allclose(ev(a,env,3),ev(b,env,3))
    def test_program_scoring_uses_only_frozen_dev_block(self):
        from neuroforge_ps.demo import run
        from unittest.mock import patch
        from neuroforge_ps import demo
        original=demo.score_on_block
        calls=[]
        def logged(program,seeds,steps=80):
            calls.append(tuple(seeds))
            return original(program,seeds,steps=steps)
        with patch.object(demo,'score_on_block',side_effect=logged):
            results=run(seed=101,count=2,steps=6)
        first_holdout=calls.index(HOLDOUT_BLOCK)
        self.assertTrue(all(z==DEV_BLOCK for z in calls[:first_holdout]))
        self.assertTrue(all(z==HOLDOUT_BLOCK for z in calls[first_holdout:]))
        self.assertEqual(results['generated_count'],2)
