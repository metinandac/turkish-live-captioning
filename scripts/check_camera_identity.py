"""Real-model session identity smoke check using two official example photos.

No camera, image files, face crops, features or reports are written.
Photo placement/brightness changes are not physical head-turn validation.
"""

from pathlib import Path
import sys
import time
import urllib.request

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from turkce_altyazi.camera import FaceLandmarkerDetector
from turkce_altyazi.face_tracking import FaceTracker


def main():
    images=[]
    model=None
    tracker=FaceTracker()
    stamp=1_000_000_000
    timings=[]
    diagnostic={}
    try:
        for name in ('portrait.jpg','business-person.png'):
            with urllib.request.urlopen('https://storage.googleapis.com/mediapipe-assets/'+name,timeout=30) as response:
                data=response.read(8*1024*1024+1)
            if len(data)>8*1024*1024:
                raise RuntimeError('Example image exceeds size limit')
            image=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError('Example image could not be decoded')
            height,width=image.shape[:2]
            scale=640/max(height,width)
            resized=cv2.resize(image,(round(width*scale),round(height*scale)))
            cell=np.zeros((640,640,3),dtype=np.uint8)
            h,w=resized.shape[:2]
            cell[(640-h)//2:(640-h)//2+h,(640-w)//2:(640-w)//2+w]=resized
            image.fill(0);resized.fill(0)
            images.append(cell)
        model=FaceLandmarkerDetector()
        # The source photos have different head/body scales. Use equal face-centred
        # contexts, so the two-face fixture tests association rather than tiny heads.
        for index,image in enumerate(images):
            detections=model.detect(image,index)
            assert len(detections)==1,'Example face not detected'
            x1,y1,x2,y2=detections[0].box
            pad=max(x2-x1,y2-y1)*.4
            h,w=image.shape[:2]
            crop=image[max(0,int((y1-pad)*h)):min(h,int((y2+pad)*h)),
                       max(0,int((x1-pad)*w)):min(w,int((x2+pad)*w))]
            cell=cv2.resize(crop,(640,640))
            image.fill(0)
            images[index]=cell

        def observe(frame):
            nonlocal stamp
            stamp+=150_000_000
            started=time.monotonic()
            detections=model.detect(frame,stamp//1_000_000)
            features=model.appearance(frame,detections)
            diagnostic['faces']=len(detections)
            diagnostic['usable']=[value is not None for value in features]
            diagnostic['similarities']=[[round(tracker._similarity(person,value),3)
                                         for person in tracker.people.values()] if value is not None else []
                                        for value in features]
            try:
                result=tracker.update(detections,stamp,features)
            finally:
                for feature in features:
                    if feature is not None:feature.fill(0)
            timings.append(time.monotonic()-started)
            return sorted(result.faces,key=lambda face:face.detection.box[0])

        for _ in range(3):a=observe(images[0])
        assert len(a)==1 and a[0].track_id==1,'First identity enrollment failed'
        # A long absence retires geometry but retains the session template.
        stamp+=5_000_000_000
        tracker.update([],stamp,[])
        changed=cv2.convertScaleAbs(images[0],alpha=.95,beta=3)
        for _ in range(3):a=observe(changed)
        changed.fill(0)
        assert a[0].track_id==1,'Returning example did not recover its identity'
        # A different face at the same location must not inherit ID 1.
        for _ in range(3):b=observe(images[1])
        assert len(b)==1 and b[0].track_id==2,'Different example was not separated'
        pair=np.concatenate(images,axis=1)
        try:
            for _ in range(3):both=observe(pair)
            if [face.track_id for face in both]!=[1,2]:
                print('Pair diagnostics:',diagnostic,'IDs/states:',[(f.track_id,f.state) for f in both])
            assert [face.track_id for face in both]==[1,2],'Two-person order failed'
        finally:pair.fill(0)
        pair=np.concatenate(images[::-1],axis=1)
        try:
            for _ in range(3):both=observe(pair)
            assert [face.track_id for face in both]==[2,1],'Position swap changed identities'
        finally:pair.fill(0)
        assert len(tracker.people)==2
        print('PASS: two example identities, long return, same-position replacement, position swap')
        print(f'CPU processing mean={sum(timings)/len(timings):.3f}s max={max(timings):.3f}s; not a camera latency measurement')
    finally:
        tracker.clear()
        if model is not None:model.close()
        for image in images:image.fill(0)
    assert not tracker.people and not tracker.pending and not tracker.bindings
    print('PASS: session gallery cleared; no images/features saved')


if __name__=='__main__':main()
