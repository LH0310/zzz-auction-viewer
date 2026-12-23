"""Single-owner CUDA driver inference. No Python CUDA/torch install needed."""
import ctypes as C
import hashlib
import os
from contextlib import contextmanager
from pathlib import Path

import cv2 as cv
import numpy as np

PTX=Path(__file__).resolve().parent/'models'/'contour_cuda.ptx'
PTX_HASH='58f12179f43acb0fa65055ffc6c42fb66543b338bb98c8f6c24fdd4891cccad1'
PTR=C.c_void_p
SIZE=C.c_size_t

def packed(net,key):
    a=[net[key+str(i)] for i in range(8)]
    return np.concatenate([v.T.ravel() for v in a]).astype(np.float32,copy=False)

class CudaGrid:
    def __init__(self,net,path=PTX):
        if os.name!='nt' or C.sizeof(PTR)!=8:raise OSError('Windows x64 required')
        code=path.read_bytes()
        if hashlib.sha256(code).hexdigest()!=PTX_HASH:raise ValueError('PTX checksum')
        self.open_device()
        try:
            with self.bound():
                self.call('cuModuleLoadData',C.byref(self.module),C.c_char_p(code))
                self.kernel=self.function(b'grid_v2')
                self.rim_kernel=self.function(b'rims')
                self.symbol_kernel=self.function(b'symbols')
                self.inputs=np.empty((2,300,360,3),np.uint8)
                self.output=np.empty(2116,np.float32)
                for i,buf in enumerate((self.inputs,packed(net,'x'),packed(net,'e'),self.output)):
                    ptr=self.allocate(buf.nbytes)
                    if i in (1,2):self.upload(ptr,buf)
                self.scratch=self.allocate(120*676)
                self.auxout=self.allocate(120*6*4)
                self.table=self.allocate(485*384*4)
                self.templates=self.labels=None
        except Exception:
            self.close()
            raise

    def open_device(self):
        self.bytes=0
        self.api=C.WinDLL(str(Path(os.environ['SystemRoot'])/'System32'/'nvcuda.dll'))
        self.call('cuInit',0)
        dev=C.c_int()
        self.call('cuDeviceGet',C.byref(dev),0)
        self.dev=dev
        name=C.create_string_buffer(128)
        self.call('cuDeviceGetName',name,len(name),dev)
        self.name=name.value.decode('utf8',errors='replace')
        self.ctx=PTR()
        self.module=PTR()
        self.addresses=[]
        self.calls=0
        self.rim_calls=self.symbol_calls=0
        self.rechecks=0
        self.call('cuDevicePrimaryCtxRetain',C.byref(self.ctx),dev)

    def allocate(self,n):
        ptr=PTR()
        self.call('cuMemAlloc_v2',C.byref(ptr),SIZE(n))
        self.addresses.append(ptr)
        self.bytes+=n
        return ptr

    def function(self,name):
        fn=PTR()
        self.call('cuModuleGetFunction',C.byref(fn),self.module,name)
        return fn

    def execute(self,fn,count,ptrs,output):
        params=(PTR*len(ptrs))(*(C.addressof(p) for p in ptrs))
        self.call('cuLaunchKernel',fn,count,1,1,128,1,1,0,None,params,None)
        self.call('cuMemcpyDtoH_v2',PTR(output.ctypes.data),ptrs[-1],SIZE(output.nbytes))

    def rims(self,boxes):
        # Called directly after fields(), while that frame is still resident.
        n=len(boxes)
        if not 0<n<=120:raise ValueError('invalid box count')
        rect=np.asarray(boxes,dtype=np.int32)
        if (rect.shape!=(n,4) or (rect[:,:2]<0).any() or (rect[:,2:]<1).any()
            or (rect[:,:2]+rect[:,2:]>(12,10)).any()):raise ValueError('invalid box')
        result=np.empty((n,4),np.int32)
        with self.bound():
            self.upload(self.scratch,rect.astype(np.uint8))
            self.execute(self.rim_kernel,n,(self.addresses[0],self.scratch,self.auxout),result)
        self.rim_calls+=1
        return result.tolist()

    def symbols(self,patches,bank,labels):
        n=len(patches)
        if (not 0<n<=120 or patches.shape!=(n,26,26) or patches.dtype!=np.uint8 or
            bank.shape!=(len(labels),484) or not 1<=len(labels)<=384):
            raise ValueError('symbol format')
        scores=np.empty((n,6),np.float32)
        with self.bound():
            if self.templates is not bank or self.labels is not labels:
                if labels.shape!=(len(bank),) or (labels<0).any() or (labels>=6).any():
                    raise ValueError('symbol labels')
                table=np.zeros((485,384),np.float32)
                table[-1]=-1
                table[:-1,:len(bank)]=bank.T
                table[-1,:len(bank)]=labels
                self.upload(self.table,table)
                self.templates,self.labels=bank,labels
            self.upload(self.scratch,np.ascontiguousarray(patches))
            self.call('cuMemsetD32_v2',self.auxout,0,SIZE(n*6))
            self.execute(self.symbol_kernel,n*25,(self.scratch,self.table,self.auxout),scores)
        if not np.isfinite(scores).all():raise FloatingPointError('symbol result')
        self.symbol_calls+=1
        return scores

    def check_extras(self,sample):
        # sample is still the active frame. Check the reduction and both
        # short/long edges against a CPU median before accepting this driver.
        boxes=[(0,0,1,1),(2,1,4,2),(8,3,2,4),(11,9,1,1)]
        got=self.rims(boxes)
        for (x,y,w,h),values in zip(boxes,got):
            a=sample[y*30:(y+h)*30,x*30:(x+w)*30]
            b=a.transpose(1,0,2)
            rim=np.concatenate([p[2:5,5:-5].reshape(-1,3) for p in (a,a[::-1],b,b[::-1])])
            hsv=cv.cvtColor(rim[:,None],cv.COLOR_BGR2HSV)[:,0]
            if not np.array_equal(2*np.median(hsv,0),values[:3]):
                raise ValueError('CUDA rim parity')
        patches=np.ascontiguousarray(sample[:26,:26,0][None])
        bank=patches[:,3:25,2:24].reshape(1,484).astype(np.float32)
        bank-=bank.mean()
        bank/=np.linalg.norm(bank)+.001
        scores=self.symbols(patches,bank,np.array([4]))
        if not np.allclose(scores,[[0,0,0,0,1,0]],atol=.0005):
            raise ValueError('CUDA glyph parity')

    def call(self,key,*args):
        rc=getattr(self.api,key)(*args)
        if rc:raise RuntimeError(f'{key} {rc}')

    @contextmanager
    def bound(self):
        self.call('cuCtxPushCurrent_v2',self.ctx)
        try:yield
        finally:self.call('cuCtxPopCurrent_v2',C.byref(PTR()))

    def upload(self,ptr,arr):
        self.call('cuMemcpyHtoD_v2',ptr,PTR(arr.ctypes.data),SIZE(arr.nbytes))

    def fields(self,crop):
        if crop.shape!=(300,360,3) or crop.dtype!=np.uint8:raise ValueError('grid format')
        self.inputs[0]=crop
        cv.cvtColor(self.inputs[0],cv.COLOR_BGR2HSV,dst=self.inputs[1])
        out=self.output
        with self.bound():
            self.upload(self.addresses[0],self.inputs)
            # Synchronous readback includes kernel completion.
            self.execute(self.kernel,338,self.addresses[:4],out)
        if not np.isfinite(out).all():raise FloatingPointError('grid result')
        self.calls+=1
        p=out[:1560].reshape(120,13).copy()
        links=out[1560:1778].copy()
        fraction=out[1778:1898].astype(float)/400
        code=out[1898:].astype(np.int32)
        strength=(code>>9)/(code&511)
        return p,links,fraction,strength

    def close(self):
        if not self.ctx:return
        try:
            with self.bound():
                for p in self.addresses:self.api.cuMemFree_v2(p)
                if self.module:self.api.cuModuleUnload(self.module)
        finally:
            self.api.cuDevicePrimaryCtxRelease_v2(self.dev)
            self.ctx=None

