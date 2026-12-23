# Mapping the landing site from descent images with Gaussian splatting

A lander photographs its landing site all the way down. This project turns 18 of these images into a terrain map for the rover by optimising 18 000 3D Gaussians until they reproduce the images, and compares the map with plane-sweep stereo and with the orbital elevation model known before landing.

![The fit](figures/fit.gif)

The fit on one site. It starts from stereo heights and grey spots, and passes the accuracy of the orbital elevation model after about 15 steps.

![Maps](figures/maps.png)

## Results

Mean over four simulated lunar sites and three descent paths, 40 m x 40 m around the touchdown point:

| map | height error, RMS | slope error, RMS | hazards marked correctly | hazardous ground on the rover's path |
|---|---:|---:|---:|---:|
| orbital DEM, 5 m | 0.53 m | 8.5 deg | 18 % | 3.3 m |
| plane-sweep stereo | 0.29 m | 6.4 deg | 24 % | 2.0 m |
| **Gaussian splatting** | **0.19 m** | **4.5 deg** | **66 %** | **1.3 m** |

- The map misses two thirds of the hazards for a rover. Rocks of 30 cm cover only a few pixels even in the last image, taken from 25 m.
- Bundle adjustment and the stereo start help a little. The smoothness penalty is what makes the method work.

![Results](figures/results.png)

## What the model is made of

![Gaussians](figures/gaussians.png)

A flight around the finished model, from places where no photo was taken:

![Flight around the model](figures/flyover.gif)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt      # a C compiler with OpenMP is needed for the rasteriser
cd src
python run.py       # tuning, 12 descents and three ablations; about 40 min on two cores
python figures.py   # needs results/maps_slanted.pkl, which run.py writes
python explain.py   # gaussians.png
python animate.py   # fit.gif and flyover.gif; needs ffmpeg
```

No GPU is needed: the rasteriser and its gradients are written in C and run at 20 to 40 ms per 288 x 288 image.

| file | purpose |
|---|---|
| `src/scene.py` | sites, descent paths, noisy poses, orbital DEM |
| `src/bundle.py` | feature tracks and bundle adjustment with navigation priors |
| `src/splat.py`, `src/splat.c` | Gaussian model, differentiable rasteriser, optimisation; also the plane-sweep baseline |
| `src/run.py` | experiments and rover path test |

## Limits

Images are rendered, without dust or motion blur. Gaussians are drawn as round spots without depth sorting, which is acceptable for terrain seen from above and for little else.

The topic is one of the open challenges listed in the SPRING Lab lecture of the course Space Robotic Systems, Sapienza University of Rome.
