import numpy as np
import pytest
import public_paired as ext
from devpanel import sample


def test_full_adjustment_and_subjects():
    ids=list(sample(1))
    model="example"
    data={(model,"no_press",1.):(None,{k:.92 for k in ids})}
    for i,name in enumerate(ext.METHODS[32]):
        data[(model,name,1./32)]=(None,{k:.53+i/8 for k in ids})
    obs={k:dict(full=.96,arm=.86) for k in ids}
    out=ext.compare(model,obs,data,"arm",32)
    assert out["absolute"]["best"]=="kvzip"
    assert np.allclose(out["adjusted"]["block_ci"],[4.,4.])
    assert np.allclose(out["absolute"]["against_best"]["strata_ci"],[8.,8.])
    assert out["changed_full"]==13
    with pytest.raises(ValueError):ext.compare(model,{"outside":{}},data,"arm",32)

