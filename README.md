# currents_ascii

A moving ASCII recreation of the *Currents* album cover, made entirely in code.

![Square still](currents_square.png)

Every frame is typed out in coloured ASCII characters. Each character cell gets the printable character whose shape best matches the art under it, so the flow lines come out as `/ \ | ( )` and the chrome ball as shaded `. : ! + * o O # @`.

The art underneath is generated from scratch: no image files go in. It has a ridged purple current in perspective, a chrome ball sunk into it, the red dye stripe and the turbulent wake behind the ball. As on the cover, only the wake and the wavy red-orange-yellow tail move. The straight flow upstream stays still. Every video loops seamlessly, so it works as a live wallpaper.

## The videos

| File | Size | Made for |
|---|---|---|
| [`currents_square.mp4`](currents_square.mp4) | 1080 x 1080 | the cover's own square shape |
| [`currents_wide.mp4`](currents_wide.mp4) | 1920 x 1080 | 16:9 desktop live wallpaper |
| [`currents_phone.mp4`](currents_phone.mp4) | 1080 x 2340 | phone wallpaper (Galaxy S23 FE, 19.5:9) |

Each one is an 8-second loop at 60 fps. The wide and phone versions are not stretched or padded. The scene itself carries on past the cover's edges: more of the ridged plane on the sides, and more sky above it on the phone.

## Run it

```
pip install -r requirements.txt
python currents.py
```

This writes all three videos plus a PNG still of each. Useful options:

| Option | What it does |
|---|---|
| `--format square` / `wide` / `phone` | make only one format (default: all three) |
| `--still` | only save the PNG still, no video |
| `--opacity 0.6` | fade the art towards black, 0 to 1 (default 1, as is) |
| `--grain 0.3` | add moving film grain, 0 to 1 (default 0, none) |
| `--speed 3` | how fast the turbulence moves; whole numbers keep the loop seamless (default 2) |
| `--cell 5` | character width in pixels; smaller means finer ASCII (default 5) |
| `--density 1.3` | draw every n-th flow line, so the characters can show them (default 1.3) |
| `--style pixels` | the smooth picture instead of ASCII |
| `--scale 2` | double resolution (for example 4K) |
| `--no-text` | leave out the two titles |
| `--device cpu` | force the CPU (by default it uses an NVIDIA GPU when PyTorch can see one) |

**Requirements:** Python 3.10+, numpy and Pillow, plus ffmpeg on your PATH (or `pip install imageio-ffmpeg`) to write the video.

**GPU:** PyTorch with CUDA is optional. With it, the maths runs on the GPU and the video is encoded with NVIDIA's hardware encoder. Without it, everything runs on the CPU across several cores (all but one, by default), just slower.

## How it works

- **Flow lines:** every line is a straight ray from one vanishing point beyond the top-left corner. I measured that point and the line spacing from the cover itself, so the perspective matches.
- **Ball:** the lines part around the ball's waterline using a simple flow-around-a-circle formula. The ball is lit as chrome seen from above, and its bottom is hidden below a tilted waterline where the lines lap over it.
- **Wake:** the sample points are pushed sideways by layers of waves and twists. The layers are strongest close to the ball and fade upstream. Each wave completes a whole number of cycles per loop, which is why the loop is seamless.
- **ASCII:** each cell is compared against all 95 printable ASCII characters, on both coarse brightness and fine shape. Smooth areas such as the ball are chosen by how much ink a character has, so they don't turn into stripes.

## Credit

This is fan art: a procedural tribute to the *Currents* album cover by Tame Impala. It is not affiliated with or endorsed by the band or the original artist. The original cover art and the album name belong to their owners.
