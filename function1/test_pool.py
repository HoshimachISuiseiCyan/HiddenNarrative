"""函数一未标注池回归测试。只使用临时文件和内存模型。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pool_scores
import pool_weak
import training_plan as plans
import review_store
from review_store import identity


def post(text, vote, score):
    return dict(text=text, id=text, source="test", spans=None,
                prediction=dict(vote=vote, score=score, spans=[[0, 1]] if vote else []))


class PoolTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.enterContext(patch.object(pool_weak, "DB", self.root / "mock.sqlite3"))
        self.enterContext(patch.object(pool_scores, "CACHE", self.root / "scores.json"))
        self.rows = [post("甲", 1, .85), post("乙", 0, .08), post("丙", 1, .75),
                     post("丁", 0, .25), post("戊", -1, .6)]

    def test_boundaries_and_order(self):
        self.assertEqual([pool_scores.group(r["prediction"]["score"]) for r in self.rows],
                         list(pool_scores.GROUPS))
        self.assertEqual(pool_scores.group(None), pool_scores.GROUPS[-1])
        rows = [post("甲乙丙", 1, .9), post("乙", 0, .01)]
        by_text = {r["text"]: r["prediction"] for r in rows}
        class Engine:
            def predict(self, texts, model):
                return [by_text[t] for t in texts]
        args = Engine(), {}, rows, "v", "pool", lambda *_: None
        pool_scores.predict_pool(*args, lambda: True)
        saved = pool_scores.read()
        self.assertEqual(saved["predictions"], list(by_text.values()))
        with self.assertRaises(ValueError):
            pool_scores.predict_pool(*args, lambda: False)
        self.assertEqual(saved, pool_scores.read())

    def test_partial_all_and_reviews(self):
        self.assertEqual(pool_weak.transfer(self.rows[:1], "v", "a", {}, ""), 1)
        token = pool_weak.token()
        with self.assertRaises(ValueError):
            pool_weak.transfer(self.rows, "v", "b", {}, "")
        self.assertEqual(pool_weak.transfer(self.rows, "v", "b", {identity("乙"): {}}, token), 4)
        _, data = pool_weak.snapshot()
        self.assertNotIn(identity("乙"), data)
        self.assertEqual(len(data), 4)
        merged = pool_weak.merge_rows([self.rows[0]], self.rows, data)
        self.assertEqual([r["weak"] for r in merged], [1, 1, 0, -1])
        self.assertEqual(merged[-1]["weak_spans"], [])
        self.assertEqual(merged[0]["weak_spans"], [[0, 1]])

    def test_training_priority(self):
        rows = self.rows + [post("丁！", 0, .1)]
        for split, items in (("test", [rows[2]]), ("unlabeled", rows)):
            folder = self.root / split
            folder.mkdir()
            (folder / "a.jsonl").write_text("\n".join(map(json.dumps, items)), encoding="utf8")
        pool_weak.transfer(rows, "v", "a", {}, "")
        _, data = pool_weak.snapshot()
        teacher = [dict(r, spans=[]) for r in rows]
        result = pool_weak.training_rows([rows[1]], teacher, data, self.root)
        self.assertEqual([(r["text"], r["spans"]) for r in result], [("甲", [[0, 1]]), ("丁", [])])

    def test_existing_plan_matches_inputs(self):
        self.enterContext(patch.object(plans, "DATA", self.root))
        self.enterContext(patch.object(review_store, "DB", self.root / "reviews.sqlite3"))
        teacher = dict(id="old", text="原有教师帖", source="test", spans=[])
        seed = dict(teacher, id="seed", text="人工参考", spans=[[0,2]])
        model = dict(pseudo_rows=[teacher, dict(self.rows[0], spans=[])])
        pool = self.rows + [teacher, post("甲！",1,.9)]
        for split, rows in (("train",[seed]), ("test",[self.rows[2]]), ("unlabeled",pool)):
            folder = self.root / split
            folder.mkdir()
            (folder / "a.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
        pool_weak.transfer(self.rows+[pool[-1]], "v", "a", {}, "")
        review_store.save(self.rows[1], 1, [[0,1]], number=1)
        plan = plans.build(model)
        self.assertEqual(plans.counts(plan["entries"]), {plans.BASE:1,plans.FIX:1,plans.POOL:2,plans.TEACHER:1})
        self.assertEqual({r["skip"] for r in plan["entries"] if r["skip"]},
                         {"与测试集重合","与已选正文重复","人工修正优先","模型弃权"})
        seeds, weak = plans.inputs(plan)
        self.assertEqual([r["text"] for r in seeds], ["人工参考", "乙"])
        self.assertEqual([r["text"] for r in weak], ["甲", "丁", "原有教师帖"])
        refreshed = dict(pseudo_rows=weak, teacher_rows=plan["teacher"])
        self.assertEqual(plans.build(refreshed)["digest"], plan["digest"])


if __name__ == "__main__":
    unittest.main()

