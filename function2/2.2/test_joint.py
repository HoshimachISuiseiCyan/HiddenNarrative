"""第二版回归检查。合成小样本均在内存中，不启动模型服务。"""
from unittest import TestCase
from unittest.mock import patch
import unittest
import learning
import detector
import pool_scores
from test_homophone import row
import training_plan as plans


class JointTests(TestCase):
    def setUp(self):
        self.rows = [
            row(1,"你这个沸物",[[3,5]],expansions={"沸物":"废物"}),
            row(2,"一个飞舞",[[2,4]],expansions={"飞舞":"废物"}),
            row(3,"楼主真是个沸物",[[5,7]],expansions={"沸物":"废物"}),
            row(4,"蝴蝶飞舞",[]),
            row(5,"雪花飞舞",[]),
            row(6,"今天看书",[]),
        ]
        for r in self.rows:
            r.update(kind=plans.BASE,weight=1.,skip="",label=int(bool(r["spans"])))
        self.idx=learning.index(self.rows)
        self.idx["ambiguous"]={"飞舞"}
        self.head=dict(policy="context-v2",selected=dict(cut=.50,alpha=.25),index=self.idx)

    def test_learned_audio_does_not_accept_original(self):
        self.assertEqual(list(learning.candidates("一个废物",self.idx)),[])
        self.assertEqual(list(learning.candidates("🙂一个废雾",self.idx)),[(3,5,"废物")])
        self.assertEqual(list(learning.candidates("费💬物",self.idx)),[])
        self.assertEqual(learning.alternatives("沸物",learning.index([])),())

    def test_nominal_suggestion_is_not_ignored(self):
        with patch.object(learning,"score_text",return_value=[(3,5,"废物",.95)]), \
             patch("context_check.context_choice",return_value="普通"), \
             patch("detector.restore",side_effect=AssertionError):
            p=detector.inspect("你这个飞舞",dict(head=self.head))
        self.assertEqual((p["vote"],p["spans"]),(1,[[3,5]]))
        self.assertEqual(p["details"][0]["复核"],"普通")

    def test_literal_and_quoted(self):
        with patch.object(learning,"score_text",return_value=[(2,4,"废物",.42)]), \
             patch("context_check.context_choice",return_value="普通"):
            p=learning.inspect("蝴蝶飞舞",self.head)
        self.assertEqual((p["vote"],p["fusion_vote"]),(0,-1))
        self.assertLess(learning.combine(.98,"转述",.25),.2)

    def test_clause_local(self):
        t="别叫他沸物，你才是沸物。"
        with patch.object(learning,"score_text",return_value=[(3,5,"废物",.95),(9,11,"废物",.95)]), \
             patch("context_check.context_choice",return_value="骂人"):
            p=learning.inspect(t,self.head)
        self.assertEqual(p["spans"],[[9,11]])
        self.assertEqual(p["details"][0]["判断"],"未检出")

    def test_conflict_resolution(self):
        self.assertEqual(learning.resolve([(0,2,.7),(1,3,.9),(3,5,.83),(6,9,None)],.5),{1,2})
        self.assertEqual(learning.resolve([(0,2,.7),(0,3,.7)],.5),{1})

    def test_isolated_or_missing(self):
        self.assertEqual(learning.read_context("沸物",0,2,"废物",.99,self.idx),"孤立词")
        self.assertEqual(learning.read_context("你个沸物",2,4,None,.99,self.idx),"缺少还原")
        self.assertIsNone(learning.combine(.99,"缺少还原",.2))
        self.assertEqual(pool_scores.group(.58,1),pool_scores.GROUPS[2])
        self.assertEqual(pool_scores.group(.38,0),pool_scores.GROUPS[3])
        self.assertEqual(pool_scores.group(None,-1),pool_scores.GROUPS[4])

    def test_train_without_dev_leakage(self):
        dev=[row(7,"你这个废雾",[[3,5]],expansions={"废雾":"香蕉"}),
             row(8,"落叶飞舞",[])]
        with patch("context_check.context_choice",side_effect=lambda text,a,b:"普通" if "落叶" in text else "骂人"):
            head,_,cut,_=learning.train(self.rows,dev)
        self.assertNotIn("废雾",head["index"]["observed"])
        self.assertNotIn("香蕉",head["index"]["targets"])
        self.assertEqual(head["selected"]["cut"],cut)
        self.assertEqual(head["policy"],"context-v2")

    def test_only_original_context_reaches_qwen(self):
        import context_check as c
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import os,sqlite3
        from contextlib import closing
        with TemporaryDirectory() as tmp, patch.object(c,"CACHE",Path(tmp)), \
             patch.dict(os.environ,{"FN22_TRAIN_CACHE":"1"}), \
             patch.object(c.llm,"generate",return_value={"use":"普通"}) as call:
            c.context_choice.cache_clear()
            self.assertEqual(c.context_choice("蝴蝶飞舞",2,4),"普通")
            self.assertEqual(call.call_args.args[1],{"帖子":"蝴蝶【飞舞】"})
            c.context_choice.cache_clear()
            self.assertEqual(c.context_choice("蝴蝶飞舞",2,4),"普通")
            call.assert_called_once()
            with closing(sqlite3.connect(Path(tmp)/"context-v2.sqlite3")) as db:
                key,tag=db.execute("SELECT key,usage FROM checks").fetchone()
                self.assertEqual(len(key),64)
                self.assertEqual(tag,"普通")
            c.context_choice.cache_clear()

    def test_memory_recovery_is_bounded(self):
        import local_llm as local
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from contextlib import nullcontext
        with TemporaryDirectory() as tmp, patch.object(local,"CACHE",Path(tmp)), \
             patch.object(local,"REGISTRY",Path(tmp)/"reg"), \
             patch.object(local,"server_lock",return_value=nullcontext()):
            (Path(tmp)/"llama.log").write_text("bad allocation",encoding="utf8")
            obj=local.LocalModel()
            with patch.object(obj,"_generate",side_effect=[RuntimeError(),RuntimeError(),{"use":"普通"}]) as call:
                self.assertEqual(obj.generate("test",{},{}),{"use":"普通"})
                self.assertEqual(call.call_count,3)
                self.assertEqual(obj.max_layers,0)
            (Path(tmp)/"llama.log").write_text("other problem",encoding="utf8")
            with patch.object(obj,"_generate",side_effect=RuntimeError()) as call:
                with self.assertRaises(RuntimeError):obj.generate("test",{},{})
                call.assert_called_once()

    def test_weights_compared_on_dev(self):
        self.rows[0]["weight"]=.05
        self.rows[0]["kind"]=plans.TEACHER
        with patch("context_check.context_choice",return_value="骂人"):
            head,*_=learning.train(self.rows,[row(8,"你这个废雾",[[3,5]]),row(9,"我看书",[])])
        self.assertEqual([m["weight"] for m in head["comparison"]],list(learning.WEIGHTS))


if __name__=="__main__":unittest.main()
