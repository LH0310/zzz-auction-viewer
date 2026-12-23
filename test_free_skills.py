"""Private offer and skill history regressions using synthetic OCR only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"app"))
from unittest.mock import patch
import numpy as np
from reader import Reader
from recognition import cards, history_panel
from decision.menu import choose
from game_rules import VENUES


def test_buttons():
    im=np.zeros((480,852,3),np.uint8)
    def menu(hero=7, label="免费", phase="buy"):
        def read(_, boxes):
            return [(cards.CARD_TITLES[(2704,2202,8310)[(y-109)//96]],.98) if x==598 and y%96==13
                    else (label,.94) if x==727 else ("",0.) for x,y,_,_ in boxes]
        return cards.observe(im,phase,hero,read,lambda *_:False,{},{}).rows
    rows=menu()
    assert rows==[(2704,0,False),(2202,0,False),(8310,0,False)]
    for invalid in (menu(8),menu(label=""),menu(label="购买"),menu(phase="lot")):
        assert all(price is None for _,price,_ in invalid)
    r=Reader()
    r.hero=7
    r.free_view(1,rows,0)
    job=r.free_job[1]
    result=job.result(timeout=30)
    assert set(result)==set(VENUES)
    assert all(v["slot"] in (1,2,3) for v in result.values())
    assert r.free_view(1,rows,0)["freeScenarios"]==result and r.free_job[1] is job
    assert not r.room and not r.venue and not r.facts and not r.book.entries
    r.reset()
    assert r.free_job is None
    with patch("decision.menu.quote",return_value=(200,"sample")):
        assert choose(None,{},"buy",1,rows,(),0)["cards"][0]["gain"]==200
        assert choose(None,{},"lot",1,rows,(),0)["partial"]


def test_z():
    def parse(line, body):
        return history_panel.parse((line,.94),(body,.93))
    r=Reader()
    for n in (0,1,12):
        r.reset()
        body=f"品的数量为{n}件。"
        line="所有乙级藏"+body
        entry=parse(line,body)
        assert entry==("z_count",8206,n)
        assert parse(line.replace("乙","Z"),body)==entry
        assert not parse(line,body.replace(str(n),"9"))
        assert not parse(line.replace("乙","S"),body)
        assert not parse(line.replace("数量","总占格数"),body)
        r.hero=7
        for _ in range(2):r.history.observe(r,[entry])
        assert not r.facts
        r.hero=10
        r.history.observe(r,[entry])
        assert not r.facts
        assert r.history.observe(r,[entry])["recovered"]==[8206]
        assert r.facts=={8206:n} and not r.book.entries
        assert not r.history.observe(r,[entry])["recovered"]
    r.reset()
    r.hero=10
    for _ in range(2):r.history.observe(r,[entry,("buy",8206,3)])
    assert not r.facts


if __name__=="__main__":
    test_buttons()
    test_z()
    print("PASS free menus, venue isolation, Z skill and conflicts")
