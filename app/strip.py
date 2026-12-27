"""Window placement and controls for the native auction overlay."""
import tkinter as tk
import time
from hud import DensityMotion, chart_span, chart_view
from PIL import ImageTk
from hud import VOID as CLEAR,paint,display_fields,map_hit
from native_capture import ancestor,setpos,passive_overlay

class Strip:
    def __init__(self,root,action):
        self.motion_state=DensityMotion();self.timer=None
        self.root=root;self.action=action;self.expanded=False;self.menu=None;self.before=False
        self.zoom=False;self.cell=None;self.restore_expanded=False
        root.title('拍卖大亨 · 实时助手')
        root.withdraw();root.overrideredirect(True);root.configure(bg=CLEAR)
        root.attributes('-transparentcolor',CLEAR)
        self.cv=tk.Canvas(root,highlightthickness=0,bd=0,bg=CLEAR)
        self.cv.pack(fill='both',expand=True)
        self.last_press=None
        self.cv.bind('<ButtonPress>',self.pressed)
        self.cv.bind('<ButtonPress-1>',self.click)
        self.cv.bind('<B1-Motion>',self.drag)
        self.cv.bind('<ButtonRelease-1>',lambda e:setattr(self,'start',None))
        self.cv.bind('<Button-3>',self.right_click)
        self.cv.bind('<Motion>',self.motion)
        self.cv.bind('<Leave>',lambda e:self.hover(None,None))
        self.photo=None;self.item=None;self.over=None;self.buttons=[];self.start=None;self.fixed=None
        self.s=1;self.place_key=None;self.last=None;self.hot=None;self.data={}
        self.root.update_idletasks()
        self.hwnd=ancestor(root.winfo_id(),2)
    def stop_motion(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer=None
        self.motion_state=DensityMotion()

    def hide(self):
        self.stop_motion()
        if self.place_key:
            self.root.withdraw();self.place_key=None;self.start=None
    def place(self,loc,work,top,alpha):
        x,y,W,H,s=loc
        if self.fixed:x,y=self.fixed
        l,t,r,b=work
        x=min(max(l,x),max(l,r-W));y=min(max(t,y),max(t,b-H))
        key=x,y,W,H,s,work,top,alpha
        if key==self.place_key:return
        self.work=work;self.loc=loc;self.top=top;self.alpha=alpha;self.xy=x,y
        if self.place_key is None or self.place_key[2:5]!=(W,H,s):
            self.s=s;self.last=None;self.over=None;self.hot=None;self.root.geometry(f'{W}x{H}+0+0')
        self.root.attributes('-alpha',alpha/100)
        self.root.update_idletasks()
        self.hwnd=ancestor(self.root.winfo_id(),2)
        passive_overlay(self.hwnd)
        if not self.place_key:
            self.root.deiconify()
            self.root.update_idletasks()
            # Tk can replace its wrapper when mapping a withdrawn window.
            self.hwnd=ancestor(self.root.winfo_id(),2)
            passive_overlay(self.hwnd)
        # Explicit physical position supports monitors to the left of the primary.
        setpos(self.hwnd,-1 if top else -2,x,y,W,H,0x10|0x40)
        self.place_key=key
    def pressed(self,e):
        self.last_press=time.monotonic()
    def right_click(self,e):
        self.pressed(e)
        self.action('prefs')
    def click(self,e):
        self.pressed(e)
        i,j=e.x/self.s,e.y/self.s
        for x,y,w,h,cmd in self.buttons:
            if x<=i<x+w and y<=j<y+h:
                if cmd=='map' and not self.menu:
                    if self.zoom:
                        self.expanded=self.restore_expanded
                        self.zoom=False
                    else:
                        self.restore_expanded=self.expanded
                        self.expanded=True
                        self.zoom=True
                    self.last=None;self.cell=None
                    return
                if cmd=='expand':self.zoom=False;self.cell=None
                self.action(cmd);return
        self.start=(e.x_root-self.xy[0],e.y_root-self.xy[1])
    def drag(self,e):
        if self.start:
            self.fixed=(e.x_root-self.start[0],e.y_root-self.start[1])
            self.place(self.loc,self.work,self.top,self.alpha)
    def motion(self,e):
        i,j=e.x/self.s,e.y/self.s
        hand=next((cmd for x,y,w,h,cmd in self.buttons if x<=i<x+w and y<=j<y+h),None)
        self.cv.configure(cursor='hand2' if hand else 'fleur')
        span=chart_span(self.data)
        spot=map_hit(i,j,j>132) if hand=='map' and self.zoom else None
        self.hover((i-325)/span if 325<=i<325+span and 61<=j<=105 else None,hand,spot)
    def hover(self,k,hand=None,spot=None):
        if k!=self.hot or hand!=self.over or self.cell!=spot:
            self.hot=k;self.over=hand;self.cell=spot;self.last=None

    def present(self,img,buttons):
        self.buttons=buttons
        if self.photo is not None and img.size==(self.photo.width(),self.photo.height()):
            self.photo.paste(img)
            return
        photo=ImageTk.PhotoImage(img,master=self.root)
        if self.item is None:
            self.item=self.cv.create_image(0,0,image=photo,anchor='nw')
        else:self.cv.itemconfigure(self.item,image=photo)
        self.photo=photo
    def compact(self,title,paused):
        key=(title,paused,self.over)
        if self.last==key:return
        self.stop_motion()
        self.last=key;self.data={}
        self.present(*paint({},self.s,paused=paused,over=self.over,compact=title))
    def draw(self,x,paused=False,updating=False):
        x=chart_view(x)
        if self.zoom and (not self.expanded or x.get('mode')=='done' or paused):
            self.zoom=False;self.cell=None
            if not self.menu:self.expanded=False
        if self.zoom and not self.menu:
            x=dict(x,mapZoom=True,mapCell=self.cell)
        # A stationary pointer over the plot must not disable every future reveal.
        if self.hot is not None and x.get('hist') and self.data.get('hist')!=x['hist']:
            self.hot=None
        key=(display_fields(x),paused,self.expanded,
             updating,self.hot,self.over,self.menu)
        if self.last==key:return
        self.last=key;self.data=x
        if paused or updating or self.menu:
            self.stop_motion()
        else:
            self.motion_state.observe(x,time.monotonic())
        self.redraw()

    def redraw(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer=None
        _,paused,expanded,updating,hot,over,menu=self.last
        start=time.monotonic()
        view=self.motion_state.view(self.data,start,hot is not None)
        self.present(*paint(view,self.s,expanded,paused,updating,hot,over,menu))
        if '_cursor' in view:
            # Account for raster time. No queued catch-up frames on a busy PC.
            delay=max(4,round(1000*(1/60-(time.monotonic()-start))))
            self.timer=self.root.after(delay,self.animate)

    def animate(self):
        self.timer=None
        if self.last is not None:
            self.redraw()
