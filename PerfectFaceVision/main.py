import json
import time
from datetime import datetime
from pathlib import Path

import cv2

from src.perfectfacevision.config import FaceVisionConfig
from src.perfectfacevision.face_detector import AsyncFaceDetector
from src.perfectfacevision.face_landmarks import FaceLandmarks
from src.perfectfacevision.face_tracker import FaceTracker
from src.perfectfacevision.fps_counter import FPSCounter
from src.perfectfacevision.head_pose import HeadPose
from src.perfectfacevision.behavior import analyze_blendshapes
from src.perfectfacevision.event_logger import EventLogger
from src.perfectfacevision.visualizer import Visualizer


def main():
    cfg=FaceVisionConfig()
    camera=cv2.VideoCapture(cfg.camera_index,cv2.CAP_DSHOW)
    if not camera.isOpened():
        raise RuntimeError("Não foi possível abrir a webcam.")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,cfg.camera_width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT,cfg.camera_height)

    detector=None
    try:
        detector=AsyncFaceDetector(cfg)
        tracker=FaceTracker(cfg.max_missed_frames,cfg.max_match_distance)
        visual=Visualizer(cfg); fps_counter=FPSCounter(); logger=EventLogger()
        view_modes=["mesh","points","box"]
        view_index=0
        latest_timestamp=-1
        latest_faces=[]; latest_ids=[]; latest_poses=[]; latest_signals=[]
        last_new_ids=set()
        eyes_closed_since=None
        last_closed_seconds=0.0
        head_status="UNKNOWN"
        print("PerfectFaceVision v1.2 | Q sair | M visualização | S screenshot | R reset IDs")

        while True:
            ok,frame=camera.read()
            if not ok: break
            if cfg.mirror_camera: frame=cv2.flip(frame,1)

            # AI inference is resized; drawing remains on the original-resolution frame.
            small=cv2.resize(frame,(cfg.inference_width,cfg.inference_height),
                             interpolation=cv2.INTER_AREA)
            rgb=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)
            detector.submit(rgb)

            result,result_ts=detector.get_latest()
            if result is not None and result_ts!=latest_timestamp:
                latest_timestamp=result_ts
                latest_faces=result.face_landmarks
                matrices=result.facial_transformation_matrixes or []
                blendsets=result.face_blendshapes or []
                ih,iw=cfg.inference_height,cfg.inference_width
                boxes=[]
                for lm in latest_faces:
                    pts=FaceLandmarks.to_pixels(lm,iw,ih)
                    boxes.append(FaceLandmarks.get_bounding_box(pts,iw,ih))
                valid=[(i,b) for i,b in enumerate(boxes) if b is not None]
                latest_ids=tracker.update([b for _,b in valid],iw,ih)
                id_map={i:fid for (i,_),fid in zip(valid,latest_ids)}
                latest_poses=[]; latest_signals=[]
                for i in range(len(latest_faces)):
                    latest_poses.append(HeadPose.estimate(matrices[i] if i<len(matrices) else None))
                    latest_signals.append(analyze_blendshapes(
                        blendsets[i] if i<len(blendsets) else [],
                        cfg.eye_closed_threshold
                    ))
                # Record only metadata when a new temporary track appears.
                current_ids=set(latest_ids)
                for fid in current_ids-last_new_ids:
                    logger.log("face_track_started",fid,"temporary tracking ID")
                last_new_ids=current_ids

                if latest_poses:
                    head_status=HeadPose.focus_status(
                        latest_poses[0],cfg.focus_yaw_limit,cfg.focus_pitch_limit
                    )
                else:
                    head_status="NO FACE"

                eyes_closed=bool(latest_signals) and latest_signals[0]["eyes_closed"]
                now=time.monotonic()
                if eyes_closed:
                    if eyes_closed_since is None: eyes_closed_since=now
                    last_closed_seconds=now-eyes_closed_since
                else:
                    eyes_closed_since=None
                    last_closed_seconds=0.0

            # Use normalized landmarks to draw on the full-resolution frame.
            h,w=frame.shape[:2]
            for i,lm in enumerate(latest_faces):
                pose=latest_poses[i] if i<len(latest_poses) else None
                sig=latest_signals[i] if i<len(latest_signals) else None
                fid=latest_ids[i] if i<len(latest_ids) else i+1
                visual.draw_face(frame,lm,fid,pose,sig,view_modes[view_index])

            fps=fps_counter.update()
            alert_seconds=last_closed_seconds if last_closed_seconds>=cfg.eye_closed_alert_seconds else 0.0
            visual.draw_hud(frame,fps,len(latest_faces),len(tracker.tracks),
                            view_modes[view_index],head_status,alert_seconds)
            cv2.imshow(cfg.window_name,frame)

            key=cv2.waitKey(1)&0xFF
            if key==ord("q"): break
            elif key==ord("m"):
                view_index=(view_index+1)%len(view_modes)
            elif key==ord("r"):
                tracker.reset(); last_new_ids.clear(); latest_ids=[]
                logger.log("tracker_reset","","IDs reset by user")
            elif key==ord("s"):
                Path("captures").mkdir(exist_ok=True)
                stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
                image_path=Path("captures")/f"capture_{stamp}.jpg"
                cv2.imwrite(str(image_path),frame)
                metadata={
                    "timestamp":datetime.now().astimezone().isoformat(),
                    "faces_detected":len(latest_faces),
                    "temporary_track_ids":latest_ids,
                    "head_orientation_status":head_status,
                    "view_mode":view_modes[view_index],
                    "note":"Head orientation is not a measurement of attention. Capture was user-triggered."
                }
                image_path.with_suffix(".json").write_text(
                    json.dumps(metadata,indent=2),encoding="utf-8"
                )
                logger.log("manual_screenshot","","user-triggered capture")
                print(f"Captura guardada: {image_path}")

        logger.log("session_ended","","application closed")
    finally:
        if detector is not None: detector.close()
        camera.release()
        cv2.destroyAllWindows()
        print("PerfectFaceVision encerrado.")


if __name__=="__main__":
    main()
