# Shapeshot

Turn any picture into a 3D model, right on your own PC. Drop in a photo, and
Shapeshot cuts out the subject, has an AI (TripoSR by Stability AI + Tripo)
imagine the whole 3D shape, including the back, then cleans it up and exports
it for games or 3D printing.

- **Game assets:** GLB + OBJ, triangle-count slider, vertex colors or a baked texture (UV + PNG), real-world height in meters
- **3D printing:** STL in millimetres, watertight, flat base so it sits on the bed, Z-up and placed on the plate
- Live 3D preview (color / clay / wireframe), history of everything you've made
- Runs 100% offline after setup. Your pictures never leave your PC.

## Install (one time)

1. Install **Python 3.12** from https://www.python.org/downloads/ and tick **"Add python.exe to PATH"**.
2. Make sure your **NVIDIA driver** is recent (GeForce Experience → Drivers, or nvidia.com).
3. Double-click **`setup.bat`**. It downloads about 5 GB (PyTorch with CUDA, the AI model,
   the background remover) into this folder. It takes a while. If it stops, fix the error
   and run it again; it skips the steps that already finished.

No C++ compiler or CUDA toolkit needed: Shapeshot replaces TripoSR's
`torchmcubes` dependency (the usual Windows headache) with scikit-image.

## Use

Double-click **`start.bat`**. Your browser opens Shapeshot (http://127.0.0.1:7861).
Keep the black window open while you use it; close it to quit.

1. Drop, browse or paste (Ctrl+V) a picture.
2. Hit **Make 3D model** (usually well under a minute on a GPU; the very first run is slower while the AI loads).
3. Pick **Game asset** or **3D print** on the right and export. Files go to
   `outputs\<date>-<name>\exports\` (the **Open output folder** button takes you there).

### Tips for good results
- One object, plain background, seen from slightly above/side (a 3/4 view). Product shots and figurines work great.
- Objects work better than people or full scenes. Cars, toys, shoes, furniture, creatures are good.
- If the model comes out squished or cut off, change **Subject size** (try 0.75-0.9).
- Already have a PNG with a transparent background? It's used as-is.
- **Detail: Ultra** looks sharper but uses more memory. If your GPU fills up, Shapeshot automatically retries with less memory, then falls back to the CPU.

## On your phone

There's an Android app too: see **README-PHONE.md**. Your phone takes the photo, your PC does the AI work, and it works anywhere through Tailscale.

## Settings explained

| Setting | What it does |
|---|---|
| Remove background | Cuts the subject out first (recommended) |
| Subject size | How much of the frame the object fills for the AI |
| Detail | Marching-cubes grid: 128 / 192 / 256 / 320 |
| Smoothness | Taubin smoothing passes; removes the "stair steps" without shrinking |
| Remove floating bits | Deletes small blobs not attached to the main object |
| Triangles (game) | Reduces the mesh to this many triangles |
| Bake texture (game) | UV-unwraps and paints a PNG texture (best for Unity/Unreal) |
| Flat base (print) | Slices this % off the bottom for a flat contact |

## Folder layout

```
Shapeshot/
  start.bat / setup.bat     run / install
  start-with-phone.bat      run with phone access on
  phone.py                  phone pairing + security
  android/                  the Android app (built by GitHub Actions)
  app.py                    local web server + job queue
  engine.py                 TripoSR wrapper (AI), memory fallbacks, texture bake
  mesh_tools.py             cleanup, decimation, GLB/OBJ/STL export
  web/index.html            the PC screen (three.js viewer, bundled offline in web/vendor)
  web/mobile.html           the phone screen
  triposr/                  TripoSR code (downloaded by setup)
  models/                   AI weights (downloaded by setup)
  outputs/                  everything you make
```

## Upgrading later

After a GPU upgrade (e.g. RTX 5070 Ti, 16 GB) nothing needs reinstalling: the
CUDA 12.8 PyTorch build supports both cards. Bigger cards can also run
heavier models (Hunyuan3D 2, TRELLIS.2) for sharper, better-textured results.
`engine.py` is set up so a second engine can be added next to TripoSR.

Test the UI without the AI: `set SHAPESHOT_FAKE=1` then `.venv\Scripts\python app.py`.

## Credits / licenses
- TripoSR - Stability AI & Tripo AI, MIT license
- three.js - MIT license (bundled in `web/vendor`)
- rembg - MIT license
