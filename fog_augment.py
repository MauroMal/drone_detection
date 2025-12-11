import cv2
import numpy as np
from typing import Tuple

 # Add fake fog to an image.
def add_fog(
    image: np.ndarray,
    fog_intensity: float = 0.5,

    # BGR color of the fog layer
    fog_color: Tuple[int, int, int] = (255, 255, 255),

    #controls how soft the fog looks
    blur_strength: float = 3.0,
) -> np.ndarray:
    


    # fog_intensity: 0 to 1, how strong the fog appears

    fog_intensity = float(np.clip(fog_intensity, 0.0, 1.0))

    # Create fog layer
    fog_layer = np.full_like(image, fog_color, dtype=np.uint8)

    # Blend fog layer
    foggy = cv2.addWeighted(image, 1.0 - fog_intensity, fog_layer, fog_intensity, 0)

    # haze
    if blur_strength > 0:
        sigma = blur_strength * fog_intensity
        if sigma > 0:
            foggy = cv2.GaussianBlur(foggy, (0, 0), sigmaX=sigma, sigmaY=sigma)

    return foggy
