def analyze_blendshapes(blendshape_list, eye_threshold=0.65):
    """Return visible geometric signals; not emotion or fatigue diagnoses."""
    scores={item.category_name: float(item.score) for item in (blendshape_list or [])}
    left=scores.get("eyeBlinkLeft",0.0)
    right=scores.get("eyeBlinkRight",0.0)
    smile=(scores.get("mouthSmileLeft",0.0)+scores.get("mouthSmileRight",0.0))/2
    eyes_closed=left>=eye_threshold and right>=eye_threshold
    return {
        "eyes_closed": eyes_closed,
        "smile_signal": smile>=0.55,
        "left_blink": left,
        "right_blink": right,
        "smile_score": smile,
    }
