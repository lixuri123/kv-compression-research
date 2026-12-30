import torch

from cpu_decode import Store
from frequency_calibration import centers
import frequency_readout as v


def test_v_only():
    # Two heads, three classes. Pre/post padding must never receive a vote.
    x = torch.eye(3)
    c,m,ids = centers(x[None].expand(2,-1,-1),torch.tensor([7,8,9]))
    dictionary = dict(prototypes=c, mean=m, classes=ids)
    counts = torch.tensor([[14,13]])
    kv = torch.zeros(27,2,3)
    kv[4:6,1] = x[[2,1]]
    kv[18,1] = x[0]
    state = Store(kv,counts,15)
    pred = v.classify(state,dictionary)
    assert pred.tolist() == [9,8,7]
    kv[:,0].normal_()
    assert v.classify(state,dictionary).tolist() == pred.tolist()
    mask = torch.ones(1,2,7,dtype=torch.bool)
    mask[0,0,-1] = False
    mask[0,1,4:6] = False
    assert v.labels([0,0,0,0,9,8,7],mask).tolist() == pred.tolist()
    assert v.count_words(pred,torch.tensor([7,9])).tolist() == [1,1]


def test_control_and_ties():
    votes = {i: 10 if i < 9 else 5 for i in range(13)}
    assert v.list_hits(votes,set(range(10))) == 9.25
    assert sorted(v.shuffled(votes).values()) == sorted(votes.values())
    a = v.evaluate_tokens(torch.tensor([1,2,1,3]),torch.tensor([1,1,1,2]),torch.tensor([1]))
    assert a["word_precision"] == 1 and a["word_recall"] == 2/3


def test_center_average():
    x = torch.tensor([[[1.,2.],[4.,1.],[3.,8.]]])
    c,m,ids = centers(x,torch.tensor([7,1,7]))
    assert ids.tolist()==[1,7] and c.tolist()==[[[4.,1.],[2.,5.]]]
    assert torch.allclose(m,x.mean(1,keepdim=True))


def test_mirror_score():
    from frequency_cross import inclusions
    high = {str(i): 11 for i in range(9)}
    low = {str(i): 2 for i in range(9,13)}
    weights = inclusions({**high, **low})
    assert sum(weights.values()) == 10
    assert weights["0"] == 1 and weights["10"] == .25
