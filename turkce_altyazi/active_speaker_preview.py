"""Playback of analyzed file frames; optional audio output, never microphone."""

import time

import numpy as np

from .active_speaker_media import video_frames
from .camera import CameraOverlay
from .talknet_backend import ActiveSpeakerError

WINDOW='Turkce Altyazi - Aktif Konusmaci'


class FileAudioPlayer:
    def __init__(self,pcm,backend=None):
        if backend is None:
            import sounddevice as backend
        self.backend=backend
        self.samples=pcm.astype(np.float32)/32768
        self.offset=0
        self.dac_start=None
        self.failure=False
        self.stream=None

    def callback(self,outdata,frames,timing,status):
        if status.output_underflow or status.output_overflow:self.failure=True
        if self.dac_start is None:self.dac_start=timing.outputBufferDacTime
        count=min(frames,len(self.samples)-self.offset)
        outdata.fill(0)
        outdata[:count,0]=self.samples[self.offset:self.offset+count]
        self.offset+=count
        if self.offset>=len(self.samples):raise self.backend.CallbackStop()

    def start(self):
        try:
            self.stream=self.backend.OutputStream(samplerate=16000,channels=1,dtype='float32',callback=self.callback)
            self.stream.start()
            self.started_at=time.monotonic()
        except Exception:
            raise ActiveSpeakerError('Dosya ses çıkışı açılamadı; Windows varsayılan hoparlörünü ve 16kHz çıkışı kontrol edin.') from None

    def elapsed(self):
        if self.failure:raise ActiveSpeakerError('Önizleme ses çıkışında tampon hatası; sesli kontrol durduruldu.')
        if self.dac_start is None and time.monotonic()-self.started_at>2:
            raise ActiveSpeakerError('Önizleme ses çıkışı başlamadı; ses aygıtını kontrol edin.')
        return 0.0 if self.dac_start is None else max(0.,self.stream.time-self.dac_start)

    def close(self):
        try:
            if self.stream is not None:
                try:self.stream.abort()
                finally:self.stream.close()
        finally:self.samples.fill(0)


def draw(cv,frame,record,overlay):
    from PIL import Image,ImageDraw
    colors={'speaking':(0,190,0),'not_speaking':(0,0,230),'unknown':(0,190,255)}
    labels={'speaking':'Konuşuyor','not_speaking':'Konuşmuyor','unknown':'Belirsiz'}
    image=frame.copy()
    height,width=image.shape[:2]
    texts=[((8,8),f"t={record['time']:.3f}s | Görünen yüz: {len(record['faces'])} | q: kapat")]
    for face in record['faces']:
        x1,y1,x2,y2=face['box']
        a=(round(x1*(width-1)),round(y1*(height-1)))
        b=(round(x2*(width-1)),round(y2*(height-1)))
        cv.rectangle(image,a,b,colors[face['state']],3)
        score='' if face['score'] is None else f" | skor={face['score']:.2f}"
        identity='Kimlik belirsiz' if face['id'] is None else f"Takip ID {face['id']}"
        texts.append(((a[0],max(36,a[1]-25)),identity))
        texts.append(((a[0],min(height-26,b[1]+2)),labels[face['state']]+score))
    pil=Image.fromarray(cv.cvtColor(image,cv.COLOR_BGR2RGB));painter=ImageDraw.Draw(pil)
    for position,text in texts:painter.text(position,text,font=overlay.font,fill='white',stroke_width=2,stroke_fill='black')
    return cv.cvtColor(np.asarray(pil),cv.COLOR_RGB2BGR)


def preview(result,*,play_audio=False,cv_backend=None,player_factory=FileAudioPlayer,clock=time.monotonic):
    if cv_backend is None:
        import cv2 as cv_backend
    cv=cv_backend
    player=reader=None;window=False;shown=False;skipped=0
    try:
        overlay=CameraOverlay()
        cv.namedWindow(WINDOW,cv.WINDOW_NORMAL);window=True
        if play_audio:
            player=player_factory(result.audio);player.start()
        else:print('Önizleme sessiz; sesli doğrulama için --play-audio kullanın.',flush=True)
        origin=clock()
        def elapsed():return player.elapsed() if player else clock()-origin
        def stop():
            if cv.waitKey(1)&0xff==ord('q'):return True
            if shown:
                try:return cv.getWindowProperty(WINDOW,cv.WND_PROP_VISIBLE)<1
                except cv.error:return True
            return False
        reader=video_frames(result.path,result.info,result.start,result.end)
        for i,(t,frame) in enumerate(reader):
            if stop():break
            target=t-result.start
            while elapsed()<target:
                if stop():return
                time.sleep(.002)
            if frame is None:continue
            if elapsed()-target>.12:
                skipped+=1;continue
            height,width=frame.shape[:2]
            scale=min(1,960/width)
            if scale<1:frame=cv.resize(frame,(round(width*scale),round(height*scale)))
            rendered=draw(cv,frame,result.frames[i],overlay)
            if stop():break
            cv.imshow(WINDOW,rendered);shown=True
        if skipped:print(f'Önizleme yetişemedi: {skipped} görüntü karesi gösterilmedi; hesaplanan ASD sonuçları değişmedi.',flush=True)
    finally:
        try:
            if reader is not None and hasattr(reader,'close'):reader.close()
        finally:
            try:
                if player is not None:player.close()
            finally:
                if window:cv.destroyAllWindows()
        print('Önizleme penceresi ve varsa dosya ses çıkışı serbest bırakıldı.',flush=True)
