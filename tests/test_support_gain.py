import numpy as np
import pytest
from support_gain import geometry,hits,summarize


def test_joint_and_union():
    a=np.zeros((2,2,10),dtype=bool)
    a[0,0,1:4]=True
    a[0,1,4:6]=True
    a[1,0,3:5]=True
    b=a.copy()
    b[0,0,4:6]=True
    spans={"record":(0,6),"key":(1,3),"value":(3,6)}
    z=geometry(a,b,spans)
    assert z["value_small_votes"]==1 and z["value_large_votes"]==2
    assert z["joint_small"]==0 and z["joint_large"]==1
    assert z["layers_small"]==z["layers_large"]==1
    assert z["record_delta"]==z["value_delta"]==2
    assert z["key_delta"]==0
    with pytest.raises(ValueError):geometry(b,a,spans)


def test_score():
    assert hits("1000001 also 1000002","1000002",["1000002"])=={"hit":1,"first":0}


def test_group_sizes():
    z=dict(model="X",panel="p",budget=128,id="doc",value_small_votes=1,joint_small=1,
       value_large_votes=4,record_delta=2,value_small_complete=1,value_large_complete=2)
    data=[]
    for a,b in [(0,0),(0,1),(0,1),(1,0),(1,1)]:
        y=dict(z)
        for t in ("hit","first"):
            y.update({k+"_"+t:v for k,v in dict(full=1,small=a,base=a,large=b,alt=1).items()})
        data.append(y)
    result=summarize(data)
    assert [v["count"] for v in result]==[1,2,1,1]*2
    assert result[1]["distinct_docs"]==1 and result[1]["already_all_joint"]==2

