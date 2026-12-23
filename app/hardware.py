"""Low-frequency Windows diagnostics. Only allowlisted fields leave the process."""
import ctypes as c
import os
import queue
import re
import threading
import time
from contextlib import ExitStack, suppress
from perf_log import H, Q, U, ref, ProcessEntry, entries, Nvidia, topology

REASONS = ('forced_cpu','grid_model','driver','no_device','driver_version','memory',
           'kernel','self_test','initialization','runtime','not_initialized')
FIELDS = ('logical','physical','ramMiB','vramMiB','availableMiB','usedVramMiB','cpuPct',
          'appCpuPct','appWorkingMiB','processes','gpuPct','gpuEnginePct','appGpuEnginePct',
          'gpuMHz','gpuTempC','cpuMHz','cpuLimitPct','costMs','cudaCalls','cudaCode')


def model_name(value):
    if not isinstance(value,str):
        return None
    text=' '.join(value.split())
    # Driver and registry product labels only, never arbitrary error messages or paths.
    if re.fullmatch(r'(?:AMD|Intel|NVIDIA|Qualcomm|Snapdragon|Radeon|GeForce|Tesla|Microsoft Basic Display)[ A-Za-z0-9().@+\-®™]{1,90}',text,re.I):
        return text


def sanitize(data):
    if not isinstance(data,dict):
        return {}
    out={k:data[k] for k in FIELDS if type(data.get(k)) in (int,float) and 0<=data[k]<=100000000}
    for k in ('cpu','gpu','cudaDevice'):
        name=model_name(data.get(k))
        if name:
            out[k]=name
    for k in ('liveFallback','thermal','powerCap','cudaUsed','partialProcessRead'):
        if type(data.get(k)) is bool:
            out[k]=data[k]
    for k,options in [('runtime',('cuda','numpy-cpu')),('fallback',REASONS)]:
        if data.get(k) in options:
            out[k]=data[k]
    return out


def vision(decoder,baseline=0):
    backend=decoder.backend
    out=dict(runtime='cuda' if backend else 'numpy-cpu',cudaUsed=decoder.grid_cuda_calls>baseline,
             cudaCalls=decoder.grid_cuda_calls-baseline,liveFallback=getattr(decoder,"cuda_failed_live",False))
    if backend:
        out.update(cudaDevice=getattr(backend,"name",None))
    elif decoder.net is None:
        out['fallback']='grid_model'
    elif os.getenv('AUCTION_GRID_RUNTIME','').lower()=='cpu':
        out['fallback']='forced_cpu'
    else:
        from contour_v2 import cuda_fallback
        reason,code=cuda_fallback(decoder.cuda_error,out["liveFallback"])
        out["fallback"]=reason
        if code is not None:
            out["cudaCode"]=code
    return sanitize(out)


class Memory(c.Structure):
    _fields_=[('length',U),('load',U),('total',Q),('available',Q),('rest',Q*5)]


class WorkingSet(c.Structure):
    _fields_=[('size',U),('faults',U),('peak',c.c_size_t),('working',c.c_size_t),('rest',c.c_size_t*7)]


class System:
    def __init__(self):
        self.k=k=c.WinDLL('kernel32')
        k.OpenProcess.restype=k.CreateToolhelp32Snapshot.restype=H
        self.previous={}
        self.stamp=self.cpu=None

    def sample(self):
        k=self.k
        now=time.monotonic()
        out=dict(logical=os.cpu_count())
        mem=Memory(c.sizeof(Memory))
        if k.GlobalMemoryStatusEx(ref(mem)):
            out.update(ramMiB=mem.total>>20,availableMiB=mem.available>>20)
        idle,kern,user=Q(),Q(),Q()
        if k.GetSystemTimes(ref(idle),ref(kern),ref(user)):
            total=kern.value+user.value
            if self.cpu and total>self.cpu[0]:
                busy=1-(idle.value-self.cpu[1])/(total-self.cpu[0])
                out['cpuPct']=round(max(0,min(100,100*busy)),1)
            self.cpu=total,idle.value
        ids={os.getpid()}
        snap=H(k.CreateToolhelp32Snapshot(2,0))
        if snap.value!=H(-1).value:
            try:
                # Include only Python children, never a browser opened for details.
                for row in entries(snap,ProcessEntry,k.Process32FirstW,k.Process32NextW):
                    if row.parent==os.getpid() and row.exe.lower() in ('python.exe','pythonw.exe'):
                        ids.add(row.pid)
            finally:
                k.CloseHandle(snap)
        else:out['partialProcessRead']=True
        current={};working=0;read=0
        for pid in ids:
            handle=H(k.OpenProcess(0x0410,0,pid))
            if not handle:
                continue
            try:
                created,end,ks,us=Q(),Q(),Q(),Q()
                if k.GetProcessTimes(handle,ref(created),ref(end),ref(ks),ref(us)):
                    current[pid,created.value]=(ks.value+us.value)/1e7
                ws=WorkingSet(c.sizeof(WorkingSet))
                if k.K32GetProcessMemoryInfo(handle,ref(ws),ws.size):
                    working+=ws.working
                    read+=1
            finally:
                k.CloseHandle(handle)
        if read:
            out['appWorkingMiB']=working>>20
        if read<len(ids) or len(current)<len(ids):
            out['partialProcessRead']=True
        out['processes']=len(current)
        common=current.keys() & self.previous.keys()
        if common and self.stamp and now>self.stamp and out['logical']:
            busy=sum(max(0,current[key]-self.previous[key]) for key in common)
            out['appCpuPct']=round(min(100,100*busy/(now-self.stamp)/out['logical']),1)
            if len(common)!=len(current) or len(common)!=len(self.previous):
                out['partialProcessRead']=True
        self.previous,self.stamp=current,now
        return out,ids


class CounterItem(c.Structure):
    _fields_=[('name',c.c_wchar_p),('status',U),('value',c.c_double)]


class Engines:
    """Peak engine busy percentage, summed per engine, not a sum across engines."""
    def __init__(self,stack):
        self.api=a=c.WinDLL('pdh')
        self.query=H()
        if a.PdhOpenQueryW(None,0,ref(self.query)):
            raise OSError()
        stack.callback(a.PdhCloseQuery,self.query)
        self.handles={}
        for key,path in [('gpu',r'\GPU Engine(*)\Utilization Percentage'),
                         ('cpuMHz',r'\Processor Information(_Total)\Processor Frequency'),
                         ('cpuLimitPct',r'\Processor Information(_Total)\% Performance Limit')]:
            h=H()
            if not a.PdhAddEnglishCounterW(self.query,path,0,ref(h)):
                self.handles[key]=h
        a.PdhCollectQueryData(self.query)

    def sample(self,ids):
        from perf_log import Reading
        a=self.api
        if a.PdhCollectQueryData(self.query):
            return {}
        result={}
        for key,h in self.handles.items():
            if key!='gpu':
                value=Reading()
                if not a.PdhGetFormattedCounterValue(h,0x200|0x8000,None,ref(value)) and value.status<=1:
                    result[key]=round(value.number,1)
        h=self.handles.get('gpu')
        if not h:return result
        size,count=U(),U()
        a.PdhGetFormattedCounterArrayW(h,0x200,ref(size),ref(count),None)
        if not 0<size.value<=8388608:return result
        buf=c.create_string_buffer(size.value)
        if a.PdhGetFormattedCounterArrayW(h,0x200,ref(size),ref(count),buf):return result
        if count.value*c.sizeof(CounterItem)>len(buf):return result
        all_gpu={}; own={}
        for row in (CounterItem*count.value).from_buffer(buf):
            if row.status>1 or not row.name or not 0<=row.value<=100:continue
            match=re.match(r'pid_(\d+)_(luid_.*?_phys_\d+_eng_\d+)_',row.name)
            if not match:continue
            engine=match[2]
            all_gpu[engine]=all_gpu.get(engine,0)+row.value
            if int(match[1]) in ids:
                own[engine]=own.get(engine,0)+row.value
        if all_gpu:result['gpuEnginePct']=round(min(100,max(all_gpu.values())),1)
        if own:result['appGpuEnginePct']=round(min(100,max(own.values())),1)
        return result


def machine():
    import winreg
    out={}
    with suppress(Exception):
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            out['cpu']=winreg.QueryValueEx(key,'ProcessorNameString')[0]
    with suppress(Exception):
        rows=topology()
        if rows and len(rows)==os.cpu_count():
            out['physical']=len({r[1] for r in rows})
    with suppress(Exception):
        base=r'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,base) as root:
            for i in range(winreg.QueryInfoKey(root)[0]):
                sub=winreg.EnumKey(root,i)
                if not sub.isdigit():continue
                with suppress(OSError), winreg.OpenKey(root,sub) as key:
                    name=model_name(winreg.QueryValueEx(key,'DriverDesc')[0])
                    if not name:continue
                    out['gpu']=name
                    with suppress(OSError):
                        out['vramMiB']=winreg.QueryValueEx(key,'HardwareInformation.qwMemorySize')[0]>>20
                    break
    return sanitize(out)


class Monitor:
    """One writer (journal thread); sampling never waits for inference or vice versa."""
    def __init__(self,tick):
        self.tick=tick
        self.stop=threading.Event()
        self.latest=None
        self.pending=queue.Queue(maxsize=120)
        self.thread=threading.Thread(target=self.run,daemon=True,name='hardware-sampler')
        self.thread.start()

    def run(self):
        with ExitStack() as stack:
            fixed={};sysinfo=nv=pdh=None
            with suppress(Exception):fixed=machine()
            with suppress(Exception):sysinfo=System()
            with suppress(Exception):pdh=Engines(stack)
            with suppress(Exception):
                nv=Nvidia()
                stack.callback(nv.api.nvmlShutdown)
            while not self.stop.is_set():
                start=time.monotonic()
                out=fixed.copy();ids={os.getpid()}
                with suppress(Exception):
                    stats,ids=sysinfo.sample()
                    out.update(stats)
                with suppress(Exception):out.update(pdh.sample(ids))
                with suppress(Exception):
                    g=nv.read()
                    out.update(gpu=g.get('name'),vramMiB=g.get('total'),usedVramMiB=g.get('used'),
                               gpuPct=g.get('usage'),gpuMHz=g.get('sm'),gpuTempC=g.get('temp'),
                               thermal=g.get('thermal'),powerCap=g.get('powerCap'))
                out['costMs']=round(1000*(time.monotonic()-start),2)
                self.latest=(round(1000*(start-self.tick)),sanitize(out))
                with suppress(queue.Full):
                    self.pending.put_nowait(self.latest)
                self.stop.wait(2)

    def drain(self):
        while True:
            try:yield self.pending.get_nowait()
            except queue.Empty:return
