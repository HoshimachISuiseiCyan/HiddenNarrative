"""回归测试只在内存或系统临时目录运行，不读取或填充项目样本。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import detector
import features
import inference
import pool_weak
import review_store as store
import training_plan as plans
from spans.model import candidates, check_sets, evaluate, read_posts, text_key, valid_span


def item(role, score, word="狗"):
    return dict(word=word, role=role, score=score, note="流程检查")


def tokens(selected, prob):
    from math import log
    return [{"token":selected, "top_logprobs":[
        {"token":"Y", "logprob":log(prob)}, {"token":"N", "logprob":log(1-prob)}]}]


class Boundaries(unittest.TestCase):
    def test_clusters(self):
        symbols = ["👩🏽‍💻", "🐶", "🏳️‍🌈", "🇨🇳", "1️⃣", "🗑️", "👨‍👩‍👧‍👦", "🐶️"]
        text = "甲abcd 123 #*！" + "".join(symbols) + "终"
        positions = list(candidates(text))
        self.assertEqual([text[a:b] for a,b in positions], symbols)
        a,b = positions[0]
        self.assertTrue(valid_span(text,a,b))
        self.assertFalse(valid_span(text,a,a+1))
        self.assertFalse(valid_span(text,a,b+1))
        self.assertFalse(valid_span(text,a-1,b))
        self.assertFalse(valid_span("🐶", False, 1))

    def test_normalization(self):
        self.assertEqual(text_key(" Ａ，🗑️!"), text_key("a🗑"))
        self.assertNotEqual(text_key("#️⃣"), text_key("*️⃣"))
        self.assertNotEqual(text_key("🐶"), text_key("🐴"))

    def test_bad_labels(self):
        with TemporaryDirectory() as tmp:
            for spans in ([[0,1]], [[0,2]], [[1,2]], [[1,5],[1,5]], [[True,5]], None):
                Path(tmp,"x.jsonl").write_text(json.dumps({"text":"甲👩🏽‍💻","spans":spans}), encoding="utf-8")
                with self.assertRaises(ValueError):
                    read_posts(Path(tmp),require_labels=True)

    def test_overlap(self):
        a = dict(id=1,text="甲🐶",family=0)
        for b in (dict(id=2,text="甲，🐶"), dict(id=3,text="乙🐶",family=0),
                  dict(id=4,text="另一条🐶",original="甲🐶")):
            with self.assertRaises(ValueError):
                check_sets([a],[],[],[],[b])
        with self.assertRaises(ValueError):
            check_sets([], [a], [dict(a,original="乙")], [dict(id=4,text="乙")], [])
        with self.assertRaises(ValueError):
            check_sets([], [a], [dict(a,id=5)], [], [])


class Predictions(unittest.TestCase):
    def test_without_candidate(self):
        with patch.object(detector, "evidence", side_effect=AssertionError):
            result = detector.Detector().predict(["没有图标。","[平台表情] abc 123"])
        self.assertEqual([(p["vote"],p["fusion_vote"],p["score"]) for p in result],[(0,-1,None)]*2)

    def test_independent_occurrences(self):
        post = "不要叫他🐶东西，你才是🐶东西！"
        with patch.object(detector, "evidence", side_effect=[item("C", .01),item("A", .98)]):
            r = detector.Detector().predict([post])[0]
        start = post.rindex("🐶")
        self.assertEqual(r["spans"], [[start, start+1]])
        self.assertEqual((r["vote"],r["fusion_vote"]), (1,1))
        self.assertEqual(len(r["details"]), 2)

    def test_singleton_and_abstention(self):
        self.assertEqual(detector.Detector().predict(["👩🏽‍💻"])[0]["vote"], -1)
        with patch.object(detector,"evidence",side_effect=[item("A",.54),item("D",.05,"")]):
            p,q = detector.Detector().predict(["也许🐶","结束🎉"])
        self.assertEqual((p["vote"],p["fusion_vote"]), (-1,-1))
        self.assertEqual((q["vote"],q["fusion_vote"]), (0,-1))

    def test_long_post_keeps_late_position(self):
        text = "甲"*1000+"🐷末尾"
        with patch.object(inference.llm, "generate", return_value=({"word":"猪","use":"B"},
             [{"token":"B","top_logprobs":[{"token":"B","logprob":-.01}]}])) as generate:
            r = detector.Detector().predict([text])[0]
        self.assertEqual(r["details"][0]["span"],[1000,1001])
        fields = generate.call_args.args[1]
        self.assertIn("【🐷】", fields["原帖片段"])
        self.assertLess(len(fields["原帖片段"]),130)

    def test_verification(self):
        first = ({"word":"狗","use":"A"},[{"token":"A","top_logprobs":[{"token":"A","logprob":-.01}]}])
        for role,score,expected in [("N",.02,-1),("Y",.91,1)]:
            with patch.object(inference.llm,"generate",side_effect=[first,({"use":role},tokens(role,score))]):
                r = detector.Detector().predict(["甲🐶乙"])[0]
            self.assertEqual(r["vote"],expected)

    def test_invalid_restore(self):
        with patch.object(inference.llm, "generate", return_value=({"word":"<x>","use":"A"}, [])):
            self.assertEqual(detector.Detector().predict(["甲🐶乙"])[0]["vote"],-1)

    def test_blank_and_old_model(self):
        with self.assertRaises(ValueError):
            detector.Detector().predict(["   "])
        with self.assertRaises(ValueError):
            detector.Detector().predict(["甲"], {"revision":"old"})


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for obj, key, value in ((plans, "DATA", self.root), (store, "DB", self.root/"review.sqlite3"),
                                (pool_weak, "DB", self.root/"pool.sqlite3"), (features,"CACHE",self.root)):
            self.enterContext(patch.object(obj,key,value))

    def write(self, split, rows):
        path = self.root/split
        path.mkdir(exist_ok=True)
        (path/"temp.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")

    def test_empty(self):
        plan = plans.build(None)
        self.assertIn("尚未导入", plans.missing(plan))
        with self.assertRaises(ValueError):
            detector.Detector().train(plan)
        self.assertFalse(list(self.root.iterdir()))

    def test_review_and_abstention_priority(self):
        row = dict(id="1",text="甲🐶乙",source="临时")
        self.write("unlabeled",[row])
        self.write("weak",[dict(row,spans=[[1,2]])])
        self.assertEqual(plans.counts(plans.build(None)["entries"]),{plans.TEACHER:1})
        r = dict(row,prediction=dict(vote=-1,spans=[],score=.5))
        pool_weak.transfer([r],"demo","time",{},"")
        self.assertEqual(plans.counts(plans.build(None)["entries"]),{})
        with self.assertRaises(ValueError):
            store.save(row,1,[[0,2]])
        store.save(row,0,[])
        key = store.identity(row["text"])
        self.assertEqual(plans.counts(plans.build(None)["entries"]),{plans.FIX:1})
        with self.assertRaises(ValueError):
            store.save(row,1,[[1,2]])
        store.save(row,0,[],remove=True,expected=store.read_all()[key]["revision"])
        self.assertEqual(store.read_all(),{})

    def test_training_cache_and_evaluation(self):
        for split, prefix in (("train","甲"),("dev","乙"),("test","丙")):
            self.write(split,[dict(id=1,text=prefix+"一🐶",spans=[[2,3]]),
                              dict(id=2,text=prefix+"二🐶",spans=[])])
        plan = plans.build(None)
        self.assertFalse(plans.missing(plan))
        with patch.dict("os.environ",{"FN23_TRAIN_CACHE":"1"}), patch.object(
                features,"read_symbol",side_effect=lambda text,a,b:item("A",.99) if "一" in text else item("B",.01)) as mock:
            bundle = detector.Detector().train(plan)
            self.assertEqual(mock.call_count,4)
            self.assertEqual(bundle["candidates"],2)
            rows = read_posts(self.root/"test")
            predictions = detector.Detector().predict([r["text"] for r in rows],bundle)
            self.assertEqual(mock.call_count,6)
            features.evidence("甲一🐶",2,3)
            self.assertEqual(mock.call_count,6)
        self.assertEqual(evaluate(rows,predictions,bundle)["n"],2)
        self.assertNotIn(text_key("丙一🐶"), bundle["used_keys"])


if __name__ == "__main__":
    unittest.main()
