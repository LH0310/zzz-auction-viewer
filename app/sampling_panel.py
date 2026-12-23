def settings(self,prefs,vision=None,manual=False):
    from hud import WHITE, ASH, AQUA, YELLOW
    from decision.bid_preference import LABELS
    self.txt(19,147,'终拍偏好',13,WHITE,'bold')
    mode=prefs.get('bidPreference','return')
    hint={'return':'追求局均收益','balanced':'兼顾收益和波动','steady':'少冒险，可能少赚'}
    self.txt(87,147,hint[mode],12,ASH,'bold',124)
    for i,(key,label) in enumerate(LABELS.items()):
        self.button(219+132*i,135,126,('choose','bidPreference',key),label,'',mode==key,24)
    self.txt(19,175,'不透明度',13,WHITE,'bold')
    for i,val in enumerate((75,90,100)):
        self.button(88+65*i,163,60,('choose','alpha',val),f'{val}%','',val==prefs['alpha'],24)
    sound=prefs.get('sound',True)
    self.button(297,163,118,'sound','提示音开' if sound else '提示音关','',sound,24)
    self.button(422,163,187,'preview','试听 · '+prefs.get('preview','选购'),'',False,24)
    label=grid_runtime_label(vision)
    self.txt(19,201,'格盘识别',13,ASH)
    self.txt(91,201,label,13,AQUA if label.startswith('GPU') else YELLOW,'bold',510)
    hw=prefs.get('hardware',{})
    mode=prefs.get('sampling','balanced')
    self.txt(19,227,'估值采样',13,WHITE)
    for i,(k,v) in enumerate(zip(('balanced','smooth','quality','custom'),('自动均衡','游戏优先','精度优先','自定义'))):
        self.button(219+99*i,215,93,('choose','sampling',k),v,'',mode==k,24)
    state={'checking':'检测中','ready':'GPU 就绪','cuda':'GPU 已参与','busy':'GPU 暂缓','cpu':'CPU'}.get(hw.get('gpu'),'待检测')
    current=hw.get('current',0)
    self.txt(19,250,'历史加权 · '+state+'    '+(f'本机 {current} 路' if current else '本机待机'),12,AQUA if state=='GPU 已参与' else ASH,'bold',340)
    if mode=='custom':
        n=hw.get('limit',1)
        self.button(380,240,44,('choose','maximum',max(1,n-1)),'−','',False,21)
        self.txt(492,250,f'最多 {n} 路',12,WHITE,'bold',128,'c')
        self.button(565,240,44,('choose','maximum',min(hw.get('maximum',1),n+1)),'＋','',False,21)
    elif hw.get('physical'):
        self.txt(607,250,f"{hw['physical']} 核 · {hw['logical']} 线程",12,ASH,'bold',193,'r')
    self.button(16,263,178,'clear','清空本局并重新识别','',False,27,True)
    self.button(219,263,126,'diagnose','导出诊断','',False,27)
    self.button(483,263,126,'prefs','完成','tick',True,27)

    if manual:
        self.button(360,263,112,'manual_options','手动修正','',False,27)

def grid_runtime_label(vision):
    if not vision:return '检测中…'
    if vision.get('model')=='legacy-v28':return 'CPU · 备用模型'
    if vision.get('runtime')=='cuda':
        label='GPU · '+(vision.get('device') or 'CUDA')
    elif vision.get('runtime')=='numpy-cpu':
        why={'driver':'未检测到 CUDA 驱动','no_device':'未检测到 CUDA 设备',
             'memory':'显存不足','driver_version':'CUDA 驱动不兼容',
             'kernel':'显卡或驱动不支持当前内核','self_test':'GPU 自检未通过',
             'runtime':'GPU 运行异常','forced_cpu':'已指定 CPU'}.get(vision.get('fallback'))
        label='CPU · '+why if why else 'CPU · CUDA 不可用' if vision.get('cudaError') else 'CPU'
    else:return '待确认'
    if vision.get('error'):return label+' · 识别异常'
    return label+(' · 已识别' if vision.get('used') else ' · 待识别')
