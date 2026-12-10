import numpy as np

class FaceLandmarks:
    @staticmethod
    def to_pixels(landmarks, width, height):
        return [
            (max(0, min(width-1, int(p.x*width))),
             max(0, min(height-1, int(p.y*height))),
             float(p.z))
            for p in landmarks
        ]

    @staticmethod
    def get_bounding_box(points, width, height):
        if not points:
            return None
        coords = np.asarray([(p[0], p[1]) for p in points], dtype=np.int32)
        return (max(0, int(coords[:,0].min())),
                max(0, int(coords[:,1].min())),
                min(width-1, int(coords[:,0].max())),
                min(height-1, int(coords[:,1].max())))
