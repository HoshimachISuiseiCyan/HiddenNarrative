"""运行 python -m unittest test_initials。临时库不接触用户的 SQLite 记录。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import joblib
import pool_weak
import pool_scores
import review_store
import training_plan as plans
from detector import Detector, HEAD
from spans.model import DATA, initials, candidates, read_posts, check_sets
from threadpoolctl import threadpool_limits

class Tests(unittest.TestCase):
    def setUp(self):
        folder=Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(pool_weak,"DB",folder/"pool.sqlite3"))
        self.enterContext(patch.object(review_store,"DB",folder/"reviews.sqlite3"))
        self.enterContext(patch.object(pool_scores,"CACHE",folder/"cache.json"))

    def test_offsets(self):
        t="😅你这Ｓ.Ｂ和 n m s l，FW。a"
        self.assertEqual([initials(t[a:b]) for a,b in candidates(t)],["sb","nmsl","fw"])
        self.assertEqual(candidates("你这人总用全角ＦＷ"),[(7,9)])
        self.assertFalse(candidates("中文正文，X"))
        self.assertEqual([t[a:b] for a,b in candidates(t)],["Ｓ.Ｂ","n m s l","FW"])

    def test_isolation(self):
        sets=[read_posts(DATA/s) for s in ("train","unlabeled","weak","dev","test")]
        check_sets(*sets)
        for r in [sets[0][0],dict(sets[0][0],text="其他原文ZZ")]:
            with self.assertRaises(ValueError):
                check_sets(*sets[:4],sets[4]+[r])
        self.assertEqual([pool_scores.group(s) for s in (.85,.08,.75,.25,None)],list(pool_scores.GROUPS))

    def test_review_and_retrain(self):
        before=plans.build(None)
        row=next(r for r in before["teacher"] if r["spans"])
        t=row["text"]
        row.update(weak=1,weak_spans=row["spans"],prediction=dict(score=.88,vote=1,spans=row["spans"]))
        with self.assertRaises(ValueError):
            review_store.save(row,1,[],number=1)
        review_store.save(row,1,row["spans"],number=1,confirmed=True)
        prior=review_store.read_all()[review_store.identity(t)]["revision"]
        review_store.save(row,0,[],number=1,expected=prior)
        fixed=review_store.read_all()
        self.assertEqual(pool_weak.transfer([row],"v","now",fixed,""),0)
        with self.assertRaises(ValueError):
            review_store.save(row,1,row["spans"],number=1,expected=prior)
        plan=plans.build(None)
        selected=[r for r in plan["entries"] if r["text"]==t and not r["skip"]]
        self.assertEqual([(r["kind"],r["weight"],r["label"]) for r in selected],[(plans.FIX,1.,0)])
        with threadpool_limits(limits=2,user_api="blas"):
            model=Detector().train(plan=plan,publish=False)
        self.assertEqual(model["review_versions"],review_store.versions(fixed))
        self.assertEqual(model["training_counts"][plans.FIX],1)
        self.assertNotIn(t,{r["text"] for r in model["pseudo_rows"]})
        revision=fixed[review_store.identity(t)]["revision"]
        review_store.save(row,0,[],number=1,expected=revision,remove=True)
        self.assertEqual(plans.build(None)["digest"],before["digest"])
        pool_weak.transfer([row],"v","now",{},"")
        self.assertEqual(plans.counts(plans.build(None)["entries"])[plans.POOL],1)
        row["prediction"]=dict(vote=-1,score=.43,spans=[])
        pool_weak.transfer([row],"v","now",{},pool_weak.token())
        self.assertFalse(any(r["text"]==t and not r["skip"] for r in plans.build(None)["entries"]))

    def test_published_model(self):
        model=joblib.load(HEAD)
        self.assertEqual(model["weak_weight"],plans.WEAK_WEIGHT)
        out=Detector().predict(["你就是个fw，什么都不会做。","你这个笨蛋。","这个FW文件校验失败。"],model)
        self.assertEqual(out[0]["spans"],[[4,6]])
        self.assertEqual([x["fusion_vote"] for x in out],[1,-1,-1])
        self.assertEqual(out[1]["details"],[])
