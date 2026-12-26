"""Optional MinGW acceleration for greedy grouping, retaining the exact WBF arithmetic."""
import ctypes as c
from pathlib import Path
import numpy as np
import replay_subsets as rs

def enable():
    path=Path(__file__).with_name('clusters.dll')
    if not path.is_file():
        return
    lib=c.CDLL(str(path))
    entry=lib.assign_sorted
    entry.argtypes=[np.ctypeslib.ndpointer(np.float64,ndim=2,flags='C_CONTIGUOUS'),c.c_int,
                    np.ctypeslib.ndpointer(np.int32,ndim=1,flags='C_CONTIGUOUS')]
    entry.restype=c.c_int
    def clusters(rows):
        order=np.argsort(-rows[:,4],kind='stable')
        for label in np.unique(rows[:,5]):
            idx=order[rows[order,5]==label]
            data=np.ascontiguousarray(rows[idx,:6],dtype=np.float64)
            ids=np.empty(len(idx),np.int32)
            total=entry(data,len(idx),ids)
            assert total>=1 and ids.min()==0 and ids.max()==total-1
            groups=np.split(idx[np.argsort(ids,kind='stable')],np.bincount(ids).cumsum()[:-1])
            for part in groups:
                yield label,part
    rs.clusters=clusters

def bootstrap(data,draws):
    from area_metrics import scores,RECALL_GRID
    path=Path(__file__).with_name('clusters.dll')
    if not path.exists():
        return np.stack([scores(data,d) for d in draws])
    entry=c.CDLL(str(path)).boot
    i32=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    f64=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    entry.argtypes=[i32,np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS'),c.c_int,
                    i32,c.c_int,i32,c.c_int,f64,f64]
    entry.restype=None
    counts,rows=data
    w=np.ascontiguousarray(draws,np.int32)
    totals=w@counts
    aps=np.zeros((10,len(w)))
    for cls,(idx,tp,ok) in enumerate(rows):
        assert ok.all(), 'fast path applies to all-area AP only'
        for k in range(10):
            n=np.flatnonzero(tp[:,k])
            if not len(n): continue
            last=int(n[-1])+1
            out=np.empty(len(w))
            entry(np.ascontiguousarray(idx[:last],np.int32),np.ascontiguousarray(tp[:last,k],np.uint8),
                  last,w,w.shape[1],np.ascontiguousarray(totals[:,cls],np.int32),len(w),RECALL_GRID,out)
            aps[k]+=out
    aps/=(totals>0).sum(1)
    result=np.column_stack([aps.mean(0),aps[0],aps[5],aps[8]])
    for i in (0,11,113,399):
        np.testing.assert_allclose(result[i],scores(data,w[i]),rtol=0,atol=1e-12)
    return result
