"""Original looping score for THE HOLLOW NIGHT. Python + numpy + scipy + ffmpeg.
Run: python generate_music.py [output-directory]. No third-party audio samples.
"""
import sys, subprocess, wave
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfilt

SR=24000
rng=np.random.default_rng(19274)
TAU=2*np.pi

def midi(n): return 440*2**((n-69)/12)
def time(d): return np.arange(round(d*SR))/SR
def env(t,a,r): return np.minimum(1,t/max(a,.0001))*np.minimum(1,np.maximum(0,(len(t)/SR-t)/max(r,.0001)))
def filt(x,cut,kind='lowpass'): return sosfilt(butter(2,cut,fs=SR,btype=kind,output='sos'),x)

class Score:
    def __init__(self,d):
        self.n=round(d*SR); self.d=self.n/SR; self.mix=np.zeros((self.n,2)); self.wet=np.zeros_like(self.mix)
    def add(self,x,at,amp=1,pan=0,wet=.25):
        i=(round(at*SR)+np.arange(len(x)))%self.n
        stereo=x[:,None]*amp*np.array([np.sqrt((1-pan)/2),np.sqrt((1+pan)/2)])
        np.add.at(self.mix,i,stereo); np.add.at(self.wet,i,stereo*wet)
    def drone(self,n,amp,cycles=1,pan=0):
        t=np.arange(self.n)/SR; phase=TAU*t/self.d; f=round(midi(n)*self.d)/self.d
        y=np.sin(TAU*f*t+.22*np.sin(phase*cycles))+.28*np.sin(TAU*2*f*t+.65)+.12*np.sin(TAU*3*f*t)
        y*=.73+.27*np.cos(phase*cycles+.7)
        self.add(y,0,amp,pan,.40)
    def note(self,n,at,d,amp,pan=0,kind='bow'):
        t=time(d); f=midi(n)
        if kind=='bow':
            p=TAU*f*t+.55*np.sin(TAU*4.3*t); x=np.sin(p)+.32*np.sin(2*p+.3)+.13*np.sin(3*p)+.08*np.sin(5*p)
            x*=env(t,min(.45,d*.35),min(.65,d*.45))*(.8+.2*np.sin(TAU*2.1*t))
        elif kind=='bell':
            x=sum(a*np.sin(TAU*f*k*t)*np.exp(-t*r) for k,a,r in [(1,1,1.2),(2.01,.34,1.8),(2.76,.23,2.1),(4.13,.12,3.2),(6.4,.06,5)])*env(t,.012,.3)
        elif kind=='pluck':
            p=TAU*f*t; x=(np.sin(p)+.32*np.sin(2*p)+.18*np.sin(3*p)+.08*np.sin(5*p))*np.exp(-t*5)*env(t,.009,.08)
        else:
            p=TAU*f*t+.25*np.sin(TAU*5.5*t); x=(np.sin(p)+.45*np.sin(2*p)+.22*np.sin(3*p)+.12*np.sin(4*p))*env(t,.035,.12)
        self.add(x,at,amp,pan,.65 if kind=='bell' else .32)
    def drum(self,at,amp,kind='low',pan=0):
        t=time(.8 if kind=='low' else .46); noise=rng.normal(0,1,len(t))
        if kind=='low':
            p=TAU*(43*t+63*(1-np.exp(-t*28))/28); x=np.sin(p)*np.exp(-t*7)+.18*filt(noise,900)*np.exp(-t*14)
        elif kind=='metal':
            x=(.35*filt(noise,3000,'highpass')+.18*np.sin(TAU*593*t)+.12*np.sin(TAU*881*t))*np.exp(-t*13)
        else:
            x=(.6*filt(noise,1300)+.2*np.sin(TAU*118*t))*np.exp(-t*15)
        self.add(x*env(t,.006,.07),at,amp,pan,.25)
    def air(self):
        # Periodic filtered noise for a wind bed, seamless at the wrap.
        x=rng.normal(0,1,self.n); freq=np.fft.rfftfreq(self.n,1/SR); spec=np.fft.rfft(x)
        y=np.fft.irfft(spec*(freq/100+1e-9)/(1+(freq/220)**3)/(1+(35/(freq+1e-6))**2),n=self.n)
        y/=max(np.std(y),.0001); t=np.arange(self.n)/SR
        self.add(y*(.63+.37*np.cos(TAU*t/self.d*3)),0,.014,-.3,.6)
    def export(self,path,peak):
        for delay,level in [(0.093,.19),(.157,.16),(.241,.16),(.381,.13),(.613,.12),(.907,.08),(1.31,.06),(1.73,.04),(2.27,.03)]:
            self.mix+=np.roll(self.wet[:,::-1],round(delay*SR),axis=0)*level
        y=np.tanh(self.mix*1.05); y*=peak/max(np.max(np.abs(y)),1e-6)
        wav=path.with_suffix('.wav')
        with wave.open(str(wav),'wb') as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((y*32767).astype('<i2').tobytes())
        subprocess.run(['ffmpeg','-v','error','-y','-i',str(wav),'-codec:a','libmp3lame','-b:a','80k',str(path)],check=True); wav.unlink()

out=Path(sys.argv[1] if len(sys.argv)>1 else '.'); out.mkdir(parents=True,exist_ok=True)
# Exploration: 12 bars at 60 BPM. D pedal, Phrygian/tritone colors, distant bells.
a=Score(48); a.drone(26,.105,2,-.1); a.drone(38,.05,3,.2); a.drone(39,.035,1,-.35); a.air()
for i,ns in enumerate([(50,57,63),(50,56,62),(48,55,63),(49,56,62),(50,57,65),(46,53,62)]):
    for j,n in enumerate(ns): a.note(n,i*8-1.1+j*.65,8.4-j*.25,.049 if j<2 else .032,[-.55,.48,.15][j],'bow')
for at,n in [(1.5,74),(5.75,75),(12.5,69),(16.75,68),(23.25,72),(26.5,75),(33,70),(39.25,73),(43.5,62)]:
    a.note(n,at,4.8,.095,(-.45 if n%2 else .43),'bell')
for at in [0,15.5,31,44]: a.drum(at,.085,'low')
a.export(out/'exploration.mp3',.58)
# Battle: 16 bars at 112 BPM. Tension motif, bowed pulse, irregular toms and metallic hits.
bt=60/112; b=Score(64*bt); b.drone(26,.075,4); b.drone(38,.035,8,.4); b.air()
roots=[38,38,39,38,36,36,41,39,38,38,44,39,36,39,41,37]
for bar,root in enumerate(roots):
    start=bar*4*bt
    motif=[root,root,root+1,root,root+6,root,root+1,root+7] if bar%2==0 else [root,root+7,root,root+1,root,root+6,root,root+1]
    for j,n in enumerate(motif):
        b.note(n,start+j*.5*bt,.39*bt,.115 if j%2==0 else .078,-.28,'stab')
        if j in [0,3,4,7]: b.note(n+12,start+j*.5*bt,.32*bt,.040,.36,'pluck')
    for j in ([0,1.5,2.5,3.5] if bar%4==3 else [0,1.5,2.75]): b.drum(start+j*bt,.25 if j==0 else .16,'low',-.05)
    for j in [1,3]: b.drum(start+j*bt,.13,'tom',.2 if j==1 else -.24)
    for j in [.5,1.75,2.5,3.75]: b.drum(start+j*bt,.055,'metal',.45 if j<2 else -.45)
    if bar%4 in [0,2]:
        for k,n in enumerate([root+24,root+25,root+30]): b.note(n,start+k*.75*bt,2.4*bt,.041,[-.55,.5,.1][k],'bow')
    if bar%4==3: b.note(root+30,start+2*bt,2.2*bt,.07,.28,'bell')
b.export(out/'battle.mp3',.80)
