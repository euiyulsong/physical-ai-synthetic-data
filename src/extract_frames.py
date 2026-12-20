"""Decode the top-camera video once into a 240x320 uint8 memmap aligned with the global frame index."""
import av
import numpy as np
from PIL import Image
from common import DATA, WORK

VIDEO = f"{DATA}/videos/observation.images.top/chunk-000/file-000.mp4"
N = 19631


def main():
    mm = np.lib.format.open_memmap(f"{WORK}/top_240x320.npy", mode="w+", dtype=np.uint8, shape=(N, 240, 320, 3))
    c = av.open(VIDEO)
    i = 0
    for frame in c.decode(video=0):
        img = frame.to_image().resize((320, 240), Image.BILINEAR)
        mm[i] = np.asarray(img)
        i += 1
    mm.flush()
    print("decoded", i, "frames (expected", N, ")")


if __name__ == "__main__":
    main()
