"""Exact integer summaries for the auction catalogue. One thread per simulated board."""
import ctypes as ct
import numpy as np
from game_rules import ITEMS, GRADES, CATS

ROWS, CELLS = 16384, 786432
SIZE = CELLS + ROWS * 24
items = ITEMS + [["C", CATS[0], 0, 0, 0]]
LOOKUP = tuple(np.array(a, dtype=np.int64) for a in (
    [GRADES.index(c[0])+1 if c[-1] else 0 for c in items],
    [CATS.index(c[1])+1 if c[-1] else 0 for c in items],
    [c[2]*c[3] for c in items], [c[4] for c in items]))

def views(buf):
    raw = np.frombuffer(buf, np.uint16)
    return raw[:CELLS], raw[CELLS:].view(np.uint32).reshape(ROWS,12)

def source():
    # Accumulate in registers. Empty catalogue entry has grade, area and price zero.
    init = ''.join(f'mov.u32 r{i},0; ' for i in range(12,24))
    sums = ''.join(f'setp.eq.u32 p1,r9,{i}; @p1 add.u32 r{13+i},r{13+i},r10; @p1 add.u32 r{18+i},r{18+i},1; ' for i in range(1,6))
    save = ''.join(f'st.global.u32 [d7+{4*i}],r{12+i}; ' for i in range(12))
    return f"""
.visible .entry board_sum(.param .u64 ids,.param .u64 tab,.param .u32 rows,.param .u32 cols,.param .u64 output)
{{
.reg .b32 r<24>; .reg .b64 d<9>; .reg .pred p<2>;
ld.param.u32 r0,[rows]; ld.param.u32 r1,[cols];
mov.u32 r2,%ctaid.x; mov.u32 r3,%tid.x; mad.lo.u32 r4,r2,128,r3;
setp.ge.u32 p0,r4,r0; @p0 ret;
ld.param.u64 d0,[ids]; ld.param.u64 d1,[tab]; ld.param.u64 d2,[output];
mul.lo.u32 r5,r4,r1; mul.wide.u32 d3,r5,2; add.u64 d3,d0,d3;
mov.u32 r6,0; {init}
next_item:
ld.global.u16 r7,[d3]; mul.wide.u32 d4,r7,12; add.u64 d5,d1,d4;
ld.global.u32 r9,[d5]; ld.global.u32 r10,[d5+4]; ld.global.u32 r11,[d5+8];
add.u32 r12,r12,r11; add.u32 r13,r13,r10; {sums}
add.u64 d3,d3,2; add.u32 r6,r6,1; setp.lt.u32 p0,r6,r1; @p0 bra next_item;
mul.wide.u32 d6,r4,48; add.u64 d7,d2,d6; {save} ret;
}}
""".encode('ascii')

def load(g):
    q,_,area,price=LOOKUP
    for col in (q,area,price):
        if col.min()<0 or int(col.max())*120 >= 2**32: raise ValueError('overflow')
    table=np.column_stack([q,area,price]).astype(np.uint32)
    tab=g.allocate(table.nbytes)
    g.upload(tab,table)
    ids=g.allocate(CELLS*2)
    out=g.allocate(ROWS*48)
    kernel=g.function(b'board_sum')
    def run(x,y):
        n,k=x.shape
        if not (0<n<=ROWS and 0<k<=120 and n*k<=CELLS and x.dtype==np.uint16
                and x.flags.c_contiguous and x.max()<len(items)
                and y.shape==(n,12) and y.dtype==np.uint32 and y.flags.c_contiguous):
            raise ValueError('board dimensions')
        g.upload(ids,x)
        g.execute(kernel,(n+127)//128,(ids,tab,ct.c_uint(n),ct.c_uint(k),out),y)
    x=np.arange(129*43,dtype=np.uint16).reshape(129,43)%len(items)
    y=np.empty((129,12),np.uint32)
    run(x,y)
    expected=np.stack([price[x].sum(1),area[x].sum(1)]+
        [(area[x]*(q[x]==i)).sum(1) for i in range(1,6)]+
        [(q[x]==i).sum(1) for i in range(1,6)],axis=1)
    if not np.array_equal(y,expected): raise ValueError('board parity')
    return run
