import csv
from io import StringIO
from breadth_report import export_rows
from pilot_report import csv_text


def test_export_with_angular_proxy():
    q={"full":{"arm":"full","tokens":[1],"pred":"anything","read_mse":None},
       "64.angular":{"arm":"64.angular","proxy":.31,"read_mse":.41}}
    content=csv_text(list(export_rows(q)))
    rows=list(csv.DictReader(StringIO(content)))
    assert rows==[dict(arm="full",proxy="",read_mse=""),
                  dict(arm="64.angular",proxy="0.31",read_mse="0.41")]
    assert "proxy" not in q["full"]

