import cv2
import mediapipe as mp

GREEN=(90,225,145); CYAN=(220,195,90); WHITE=(245,248,250)
MUTED=(165,178,190); PANEL=(28,34,42); ORANGE=(40,165,255)

class Visualizer:
    def __init__(self,config):
        self.config=config
        try:
            self.connections=mp.solutions.face_mesh.FACEMESH_TESSELATION
        except Exception:
            self.connections=[]

    def draw_face(self,frame,landmarks,face_id,pose=None,signals=None,mode="mesh"):
        h,w=frame.shape[:2]
        pts=[(int(p.x*w),int(p.y*h)) for p in landmarks]
        if not pts: return
        x1=max(0,min(x for x,y in pts)); y1=max(0,min(y for x,y in pts))
        x2=min(w-1,max(x for x,y in pts)); y2=min(h-1,max(y for x,y in pts))
        cv2.rectangle(frame,(x1,y1),(x2,y2),GREEN,2,cv2.LINE_AA)
        label=f" FACE ID {face_id:02d} "
        (tw,th),_=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.55,2)
        ly=max(5,y1-th-14)
        cv2.rectangle(frame,(x1,ly),(x1+tw+12,ly+th+10),PANEL,-1)
        cv2.putText(frame,label,(x1+6,ly+th+3),cv2.FONT_HERSHEY_SIMPLEX,.55,GREEN,2,cv2.LINE_AA)

        if mode=="points":
            for x,y in pts:
                if 0<=x<w and 0<=y<h: cv2.circle(frame,(x,y),1,CYAN,-1,cv2.LINE_AA)
        elif mode=="mesh" and self.connections:
            for a,b in self.connections:
                if a<len(pts) and b<len(pts):
                    cv2.line(frame,pts[a],pts[b],CYAN,1,cv2.LINE_AA)

        if pose:
            text=f"YAW {pose['yaw']:+.1f}  PITCH {pose['pitch']:+.1f}  ROLL {pose['roll']:+.1f}"
            cv2.putText(frame,text,(x1,min(h-10,y2+20)),cv2.FONT_HERSHEY_SIMPLEX,.4,WHITE,1,cv2.LINE_AA)
        if signals:
            tags=[]
            if signals["smile_signal"]: tags.append("SMILE SIGNAL")
            if signals["eyes_closed"]: tags.append("EYES CLOSED")
            if tags:
                cv2.putText(frame," / ".join(tags),(x1,min(h-28,y2+39)),
                            cv2.FONT_HERSHEY_SIMPLEX,.42,ORANGE,1,cv2.LINE_AA)

    def draw_hud(self,frame,fps,face_count,track_count,mode,status,closed_seconds):
        h,w=frame.shape[:2]
        overlay=frame.copy()
        cv2.rectangle(overlay,(14,14),(min(w-14,520),112),PANEL,-1)
        cv2.addWeighted(overlay,.86,frame,.14,0,frame)
        cv2.putText(frame,"PERFECT",(30,47),cv2.FONT_HERSHEY_SIMPLEX,.72,WHITE,2,cv2.LINE_AA)
        cv2.putText(frame,"FACE VISION",(158,47),cv2.FONT_HERSHEY_SIMPLEX,.72,GREEN,2,cv2.LINE_AA)
        cv2.circle(frame,(34,70),4,GREEN,-1,cv2.LINE_AA)
        cv2.putText(frame,"ASYNC LIVE STREAM  /  LOCAL PROCESSING",(47,75),
                    cv2.FONT_HERSHEY_SIMPLEX,.38,MUTED,1,cv2.LINE_AA)
        cv2.putText(frame,f"FACES {face_count}   FPS {fps:.1f}   TRACKS {track_count}",
                    (30,99),cv2.FONT_HERSHEY_SIMPLEX,.48,WHITE,1,cv2.LINE_AA)
        cv2.putText(frame,f"VIEW: {mode.upper()}   HEAD: {status}",
                    (18,h-42),cv2.FONT_HERSHEY_SIMPLEX,.45,GREEN,1,cv2.LINE_AA)
        if closed_seconds>0:
            cv2.putText(frame,f"EYES CLOSED SIGNAL: {closed_seconds:.1f}s",
                        (18,h-64),cv2.FONT_HERSHEY_SIMPLEX,.45,ORANGE,1,cv2.LINE_AA)
        cv2.putText(frame,"Q Quit | M View | S Screenshot | R Reset IDs",
                    (18,h-18),cv2.FONT_HERSHEY_SIMPLEX,.43,WHITE,1,cv2.LINE_AA)
