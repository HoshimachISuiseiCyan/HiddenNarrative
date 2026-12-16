"""用当前训练清单比较验证集指标，不更新正式模型，不预测测试集。"""
import csv
from unittest.mock import patch
from threadpoolctl import threadpool_limits
import training_plan as plans
from detector import Detector, ROOT

def main():
    d=Detector()
    results=[]
    for w in (.01,.025,.05,.1,.2,.4):
        with patch.object(plans,"WEAK_WEIGHT",w), threadpool_limits(limits=2,user_api="blas"):
            plan=plans.build(None)
            m=d.train(plan=plan,publish=False)
        results.append([w,m["dev_n"],m["cut"],m["dev_f1"],m["training_digest"]])
        print(*results[-1][:4])
    with (ROOT/"results"/"validation_weights.csv").open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.writer(f)
        out.writerow(["弱标签权重","验证条数","决策值门槛","验证F1","训练清单摘要"])
        out.writerows(results)

if __name__=="__main__":
    main()
