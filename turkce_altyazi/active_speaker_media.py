"""File PTS alignment, bounded decoding and official TalkNet face crops."""

from dataclasses import dataclass
import math

from .talknet_backend import ActiveSpeakerError


@dataclass(frozen=True)
class MediaInfo:
    duration: float
    origin: float
    audio_start: float
    video_start: float
    source_fps: float
    video_end: float


def media_info(path):
    import av
    with av.open(str(path)) as container:
        if not container.streams.video or not container.streams.audio:
            raise ActiveSpeakerError('Ses ve görüntü akışı içeren bir video gereklidir.')
        video,audio=container.streams.video[0],container.streams.audio[0]
        if container.duration is None or video.start_time is None or audio.start_time is None:
            raise ActiveSpeakerError('Video süre/başlangıç zaman damgaları bulunamadı.')
        origin=(container.start_time or 0)/1e6
        if video.duration is None:
            raise ActiveSpeakerError('Görüntü akışının bitiş zamanı bulunamadı.')
        return MediaInfo(container.duration/1e6,origin,float(audio.start_time*audio.time_base)-origin,
                         float(video.start_time*video.time_base)-origin,float(video.average_rate or 0),
                         float((video.start_time+video.duration)*video.time_base)-origin)


def decode_audio(path,info,start,end,stats=None):
    import av
    import numpy as np
    output=np.zeros(round((end-start)*16000),dtype=np.int16)
    coverage=np.zeros(len(output),dtype=bool)
    resampler=av.AudioResampler(format='s16',layout='mono',rate=16000)
    previous_end=None
    if stats is None:stats={}
    stats.update(jitter_adjustments=0,max_jitter_samples=0,jitter_tolerance_samples=32)
    def put(frame):
        nonlocal previous_end
        if frame.pts is None:
            raise ActiveSpeakerError('Seste zaman damgası yok; sessizce hizalanamaz.')
        offset=round((float(frame.pts*frame.time_base)-info.origin-start)*16000)
        values=frame.to_ndarray().reshape(-1)
        # AAC/container PTS quantization can overlap adjacent packets by <2ms.
        # Keep every PCM sample, anchored to the first PTS; report all snapping.
        if previous_end is not None and 0<abs(offset-previous_end)<=32:
            stats['jitter_adjustments']+=1
            stats['max_jitter_samples']=max(stats['max_jitter_samples'],abs(offset-previous_end))
            offset=previous_end
        previous_end=offset+len(values)
        left,right=max(0,offset),min(len(output),offset+len(values))
        if right>left:
            if coverage[left:right].any():
                raise ActiveSpeakerError('Seste örtüşen zaman damgaları var; otomatik hizalama durduruldu.')
            output[left:right]=values[left-offset:right-offset]
            coverage[left:right]=True
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            if frame.pts is not None and float(frame.pts*frame.time_base)-info.origin>end+.1:
                break
            for result in resampler.resample(frame):put(result)
        for result in resampler.resample(None):put(result)
    # Leading offset/gaps remain zero, and coverage separately marks absent audio.
    return output,coverage


def nearest_frames(decoded,times):
    """Nearest PTS, ties prefer earlier frame; never infer time from frame count."""
    iterator=iter(decoded)
    previous=next(iterator,None)
    if previous is None:
        raise ActiveSpeakerError('Videodan kare okunamadı.')
    following=next(iterator,None)
    for target in times:
        while following is not None and following[0]<=target:
            if following[0]<=previous[0]:
                raise ActiveSpeakerError('Video kare zamanları artmıyor.')
            previous=following
            following=next(iterator,None)
        chosen=previous
        if following is not None and abs(following[0]-target)<abs(previous[0]-target):
            chosen=following
        if abs(chosen[0]-target)>.12:
            yield target,None
        else:
            yield target,chosen[1]


def video_frames(path,info,start,end):
    import av
    import numpy as np
    with av.open(str(path)) as container:
        def decoded():
            for frame in container.decode(video=0):
                if frame.pts is None:
                    raise ActiveSpeakerError('Görüntüde zaman damgası yok.')
                t=float(frame.pts*frame.time_base)-info.origin
                if t<start-.2:continue
                image=frame.to_ndarray(format='bgr24')
                rotation=getattr(frame,'rotation',0)
                if rotation in (90,-270):image=np.rot90(image,1).copy()
                elif rotation in (-90,270):image=np.rot90(image,-1).copy()
                elif abs(rotation)==180:image=np.rot90(image,2).copy()
                elif rotation not in (0,None):
                    raise ActiveSpeakerError('Video dönüşü 90 derecenin katı değil; önceden dönüştürün.')
                yield t,image
                if t>end+.2:break
        count=math.ceil((end-start)*25-1e-8)
        times=(start+i/25 for i in range(count))
        for t,frame in nearest_frames(decoded(),times):
            yield t,frame if info.video_start<=t<info.video_end else None


def crop_parameters(boxes,width,height):
    import numpy as np
    from scipy.ndimage import median_filter
    rows=np.asarray(boxes,dtype=float)*np.array([width,height,width,height])
    x=(rows[:,0]+rows[:,2])/2
    y=(rows[:,1]+rows[:,3])/2
    size=np.maximum(rows[:,2]-rows[:,0],rows[:,3]-rows[:,1])/2
    # Offline ±6-frame context, same 13-point median; edge replication avoids
    # upstream zero-padding shrinking short-track boundary boxes to zero.
    return np.stack([median_filter(x,13,mode='nearest'),median_filter(y,13,mode='nearest'),
                     median_filter(size,13,mode='nearest')],axis=1)


def talknet_crop(frame,parameters):
    import cv2
    import numpy as np
    x,y,size=parameters
    if size<2:
        raise ActiveSpeakerError('Yüz kırpma boyutu çok küçük.')
    pad=int(size*1.8)
    padded=np.pad(frame,((pad,pad),(pad,pad),(0,0)),constant_values=110)
    x+=pad;y+=pad
    face=padded[int(y-size):int(y+size*1.8),int(x-size*1.4):int(x+size*1.4)]
    if not face.size:
        raise ActiveSpeakerError('Yüz kırpması boş.')
    gray=cv2.cvtColor(cv2.resize(face,(224,224)),cv2.COLOR_BGR2GRAY)
    return gray[56:168,56:168].copy()
