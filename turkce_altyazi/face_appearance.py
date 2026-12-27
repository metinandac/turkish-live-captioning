"""Local YuNet alignment and SFace descriptors; no images/features are saved."""

from .config import PROJECT_ROOT
from .face_tracking import iou

ASSETS = (
    ('face_detection_yunet_2023mar.onnx',
     '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4',
     'face_detection_yunet'),
    ('face_recognition_sface_2021dec.onnx',
     '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79',
     'face_recognition_sface'),
)


class FaceAppearance:
    def __init__(self):
        import cv2
        import numpy as np
        from .camera import ensure_model

        self.cv=cv2
        buffers=[]
        for filename,digest,directory in ASSETS:
            url=f'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{directory}/{filename}'
            path=ensure_model(PROJECT_ROOT/'models'/filename,url=url,digest=digest,
                              max_bytes=64*1024*1024,label=directory)
            buffers.append(np.frombuffer(path.read_bytes(),dtype=np.uint8))
        # Buffer overloads support Turkish Windows paths without native fopen.
        empty=np.empty(0,dtype=np.uint8)
        self.detector=cv2.FaceDetectorYN.create('onnx',buffers[0],empty,(320,320),.9,.3,100)
        self.recognizer=cv2.FaceRecognizerSF.create('onnx',buffers[1],empty)

    @staticmethod
    def quality(row,width,height):
        import numpy as np
        if not np.isfinite(row).all():
            return dict(reason='yunet_nonfinite')
        check=dict(reason='ok',face_score=float(row[14]),score_min=.9,
                   min_side_px=float(min(row[2:4])),min_side_required=64)
        if row[14]<.9:
            return check|dict(reason='yunet_score_low')
        if min(row[2:4])<64:
            return check|dict(reason='face_too_small')
        x,y,w,h=row[:4]
        if x<0 or y<0 or x+w>width or y+h>height:
            return check|dict(reason='clipped_face')
        right,left,nose,mouth_r,mouth_l=row[4:14].reshape(5,2)
        eye_width=float(left[0]-right[0])
        check.update(eye_width_px=eye_width,eye_width_min=16,eye_tilt_max=.3)
        if eye_width<16:
            return check|dict(reason='eye_distance_low')
        check['eye_tilt']=abs(float(left[1]-right[1]))/eye_width
        if check['eye_tilt']>.3:
            return check|dict(reason='eye_tilt_high')
        nose_position=float(nose[0]-right[0])/eye_width
        mouth_height=float((mouth_r[1]+mouth_l[1]-right[1]-left[1])/2)/eye_width
        check.update(nose_ratio=nose_position,nose_min=.2,nose_max=.8,
                     mouth_ratio=mouth_height,mouth_min=.2,mouth_max=1.5)
        if not .2<=nose_position<=.8:
            return check|dict(reason='nose_off_center')
        if not .2<=mouth_height<=1.5:
            return check|dict(reason='mouth_geometry')
        return check

    @staticmethod
    def usable(row,width,height):
        return FaceAppearance.quality(row,width,height)['reason']=='ok'

    def extract(self,frame,detections):
        import numpy as np
        self.diagnostics=[dict(reason='no_yunet_face',iou_min=.5,association_margin_min=.15) for _ in detections]
        if not detections:
            return []
        height,width=frame.shape[:2]
        self.detector.setInputSize((width,height))
        _,rows=self.detector.detect(frame)
        for check in self.diagnostics:
            check['yunet_faces']=0 if rows is None else len(rows)
        output=[None]*len(detections)
        if rows is None:
            return output
        pairs={}
        overlaps={}
        for i,detection in enumerate(detections):
            for j,row in enumerate(rows):
                x,y,w,h=row[:4]
                box=(float(x/width),float(y/height),float((x+w)/width),float((y+h)/height))
                score=iou(detection.box,box)
                overlaps[i,j]=score
                if score>=.5:
                    pairs[i,j]=score
        for i in range(len(detections)):
            check=self.diagnostics[i]
            check['best_iou']=max((s for (index,j),s in overlaps.items() if index==i),default=0)
            candidates=sorted(((score,j) for (index,j),score in pairs.items() if index==i),reverse=True)
            if not candidates:
                check['reason']='association_iou_low'
                continue
            check['association_margin']=candidates[0][0]-candidates[1][0] if len(candidates)>1 else None
            if len(candidates)>1 and candidates[0][0]-candidates[1][0]<.15:
                check['reason']='association_ambiguous'
                continue
            score,j=candidates[0]
            reverse=sorted(((s,index) for (index,col),s in pairs.items() if col==j),reverse=True)
            if reverse[0][1]!=i or (len(reverse)>1 and score-reverse[1][0]<.15):
                check['reason']='association_ambiguous'
                continue
            row=rows[j]
            check.update(self.quality(row,width,height))
            if check['reason']!='ok':
                continue
            aligned=self.recognizer.alignCrop(frame,row)
            try:
                gray=self.cv.cvtColor(aligned,self.cv.COLOR_BGR2GRAY)
                low,high=(float(value) for value in np.percentile(gray,(5,95)))
                # Mean luminance also depends on the face/background contents.
                # Reject missing image information, not a globally dark mean.
                check.update(brightness=float(gray.mean()),p05=low,p95=high,
                             contrast_span=high-low,contrast_min=8,
                             black_fraction=float(np.mean(gray<=4)),white_fraction=float(np.mean(gray>=251)),
                             clipped_fraction_max=.95,
                             sharpness=float(self.cv.Laplacian(gray,self.cv.CV_64F).var()),sharpness_min=60)
                if max(check['black_fraction'],check['white_fraction'])>=.95:
                    check['reason']='exposure_clipped'
                    continue
                if check['contrast_span']<8:
                    check['reason']='contrast_low'
                    continue
                if check['sharpness']<60:
                    check['reason']='sharpness_low'
                    continue
                vector=self.recognizer.feature(aligned).reshape(-1).copy()
                norm=float(np.linalg.norm(vector))
                if vector.size==128 and np.isfinite(vector).all() and norm>1e-6:
                    output[i]=vector/norm
                    check['reason']='feature_ready'
                else:
                    check['reason']='descriptor_invalid'
                vector.fill(0)
            finally:
                aligned.fill(0)
        return output

    def close(self):
        self.diagnostics=[]
        self.detector=None
        self.recognizer=None
