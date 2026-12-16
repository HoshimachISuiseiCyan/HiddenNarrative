"""不接触项目语料。模型输出用桩替代，复核记录只写临时目录。"""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import detector as d
import review_store as store
import training_plan as plans
import pool_scores
import pool_weak
from phonetics import compare
from spans.model import check_sets, valid_span

YES = ("攻击",.97,"全帖")
NO = ("正常",.01,"全帖")


def pair(raw="沸物",normal="废物"):
    return dict(raw=raw,normal=normal)


def row(i,text,spans,**extra):
    return dict(id=str(i),text=text,spans=spans,source="test",**extra)


def predict(text,proposals,uses):
    with patch.object(d,"restore",return_value=proposals), patch.object(d,"verify",side_effect=uses):
        return d.Detector().predict([text])[0]


class HomophoneTests(unittest.TestCase):
    def test_testset_browsing_does_not_infer(self):
        import review_data as rd
        r = row(1, "你是沸物", [[2,4]])
        with TemporaryDirectory() as temp, patch.object(rd,"ROOT",Path(temp)), \
             patch.object(rd,"material",return_value=[r]), patch.object(rd,"inspected") as infer:
            self.assertEqual(rd.saved_test("new","other",{}), ([r],{}))
            infer.assert_not_called()

    def test_evaluation_is_scoped_to_file_and_model(self):
        import review_data as rd
        predicted = [dict(row(1,"你是沸物",[[2,4]]), result="命中")]
        score = dict(n=1)
        with TemporaryDirectory() as temp, patch.object(rd,"ROOT",Path(temp)), \
             patch.object(rd,"material",return_value=[]),patch.object(rd,"save_history"), \
             patch.object(rd,"current_version",return_value="v"),patch.object(rd,"cache_key",return_value="k"), \
             patch.object(rd,"first_test",return_value=(predicted,score)):
            self.assertEqual(rd.evaluate_now("v",{}),score)
            self.assertEqual(rd.saved_test("v","k",{}),(predicted,score))
            self.assertEqual(rd.saved_test("v","changed",{}),([],{}))
            self.assertEqual(rd.saved_test("other","k",{}),([],{}))

    def test_training_results_are_reused_only_for_matching_holdout(self):
        import review_data as rd
        with TemporaryDirectory() as temp, patch.object(rd,"ROOT",Path(temp)), \
             patch.object(rd,"material",return_value=[]):
            folder=Path(temp)/"results"/"训练清单"/"run1"
            folder.mkdir(parents=True)
            (folder/"test_predictions.json").write_text('[{"id":"x"}]', encoding="utf8")
            (folder/"metrics.json").write_text('{"n":1}', encoding="utf8")
            model={"training_run":"run1","test_key":"k"}
            self.assertEqual(rd.saved_test("v","k",model),([{"id":"x"}],{"n":1}))
            self.assertEqual(rd.saved_test("v","new",model),([],{}))

    def test_sound(self):
        for x,y,kind in (("沸物","废物","同音同调"),("飞舞","废物","同音异调"),("脑馋","脑残","近音")):
            self.assertEqual(compare(x,y)[:2],(True,kind))
        for x,y in (("香蕉","废物"),("fw","废物"),("废物","废物"),("飞","废物"),("费💡","废物")):
            self.assertFalse(compare(x,y)[0])

    def test_same_word_different_usage(self):
        p=predict("🐶别叫他沸物，你才是沸物。",[pair(),pair()],[("引用",.02,"全帖"),YES])
        self.assertEqual((p["vote"],p["fusion_vote"],p["spans"]),(1,1,[[10,12]]))
        self.assertEqual(len(p["details"]),2)

    def test_multiple_and_unicode(self):
        p=predict("🙂你个沸物，脑馋！",[pair("脑馋","脑残"),pair()],[YES,YES])
        self.assertEqual(p["spans"],[[3,5],[6,8]])

    def test_overlap_conflict(self):
        p=predict("你这个沸物",[pair(),pair("沸","废")],[YES,YES])
        self.assertEqual((p["vote"],p["spans"]),(-1,[]))

    def test_rejected(self):
        p=predict("你这个废物，香蕉，fw",[pair(),pair("废物","废物"),pair("香蕉","废物"),pair("fw","废物")],[])
        self.assertEqual((p["vote"],p["fusion_vote"],p["spans"]),(0,-1,[]))

    def test_uncertain(self):
        for usage in [("存疑",None,"孤立词"),("攻击",.7,"全帖"),("引用",None,"分歧")]:
            p=predict("沸物",[pair()],[usage])
            self.assertEqual((p["vote"],p["fusion_vote"]),(-1,-1))
            self.assertEqual(pool_scores.group(p["score"],p["vote"]),pool_scores.GROUPS[4])
        p=predict("花间飞舞的蝴蝶",[pair("飞舞","废物")],[NO])
        self.assertEqual((p["vote"],p["fusion_vote"]),(0,-1))

    def test_long_post(self):
        p=predict("一"*111+"沸物"+"二"*149,[pair()],[YES])
        self.assertEqual(p["spans"],[[111,113]])

    def test_no_hanzi(self):
        with patch.object(d,"restore",side_effect=AssertionError):
            self.assertEqual(d.Detector().predict(["fw 123 😅"])[0]["vote"],0)
        with self.assertRaises(ValueError):
            d.Detector().predict(["  "])

    def test_span(self):
        self.assertTrue(valid_span("💬沸物",1,3))
        self.assertFalse(valid_span("💬沸物",0,3))
        self.assertFalse(valid_span("你个fw",2,4))
        self.assertFalse(valid_span("你个飞 舞",2,5))

    def test_holdout(self):
        with self.assertRaises(ValueError):
            check_sets([row(1,"测试",[],family="a")],[],[],[row(2,"测试甲",[],family="a")],[])

    def test_empty(self):
        with TemporaryDirectory() as tmp, patch.object(plans,"DATA",Path(tmp)), \
             patch.object(store,"DB",Path(tmp)/"manual.db"),patch.object(pool_weak,"DB",Path(tmp)/"pool.db"):
            plan=plans.build(None)
            self.assertTrue(plans.missing(plan))
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_review_precedence(self):
        with TemporaryDirectory() as tmp,patch.object(plans,"DATA",Path(tmp)), \
             patch.object(store,"DB",Path(tmp)/"manual.db"),patch.object(pool_weak,"DB",Path(tmp)/"pool.db"):
            r=row(1,"🐱你个沸物",None)
            r["prediction"]=dict(vote=0,score=None,spans=[])
            self.assertEqual(pool_weak.transfer([r],"v1","now",{},""),1)
            with self.assertRaises(ValueError):
                store.save(r,1,[[0,2]])
            store.save(r,1,[[3,5]])
            with self.assertRaises(ValueError):
                store.save(r,0,[])
            with patch.object(plans,"read_posts",side_effect=lambda p,**k:[r] if p.name=="unlabeled" else []):
                planned=plans.build(None)
            self.assertEqual(plans.counts(planned["entries"]),{plans.FIX:1})
            self.assertEqual(plans.inputs(planned)[0][0]["spans"],[[3,5]])
            saved=next(iter(store.read_all().values()))
            store.save(r,0,[],expected=saved["revision"],remove=True)
            self.assertFalse(store.read_all())

    def test_optional_training_in_memory(self):
        entries=[dict(r,kind=plans.BASE,label=int(bool(r["spans"])),skip="",weight=1.)
                 for r in [row(1,"你这个沸物",[[3,5]]),row(2,"请看书",[])]]
        plan=dict(entries=entries,dev=[row(3,"一个沸物",[[2,4]]),row(4,"看书",[])],
                  token="",reviews={},digest="test",test_count=1)
        model=d.Detector().train(plan)
        self.assertEqual(model["training_counts"],{plans.BASE:2})
        self.assertEqual(len(model["used_keys"]),2)
        self.assertNotIn("一个沸物",model["used_keys"])
        self.assertIn("沸物",d.hints_for("一个沸物",model))


if __name__=="__main__":
    unittest.main()
