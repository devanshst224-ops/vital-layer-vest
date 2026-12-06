# Vital Layer v1: 3D model of an athlete vitals vest

A TKS build model of a breathable compression vest. It reads heart rate, HRV, breathing and heat strain during practice and games, and flags anxiety spikes in the still moments before a big play.

| Front | Back |
|---|---|
| ![Front](assets/preview_front.png) | ![Back](assets/preview_back.png) |

## View it

- **On GitHub:** open [`assets/vest.stl`](assets/vest.stl). GitHub shows STL files in a 3D viewer you can rotate.
- **Interactive (colored, clickable parts):** turn on GitHub Pages (Settings → Pages → Deploy from branch → `main` / root). Then open `https://<your-username>.github.io/<repo-name>/`.
- **Locally:** run `python -m http.server` in this folder and open http://localhost:8000.

## What's in the model

| # | Part | What it does |
|---|---|---|
| 1 | Textile ECG electrodes (2, chest) | Silver-plated knit pads that record a single-lead ECG, giving heart rate, beat-to-beat intervals and HRV |
| 2 | Reference electrode (left ribs) | Cancels noise that reaches both chest pads at once |
| 3 | Chest breathing band | Zigzag insulated wire whose inductance changes with each breath (respiratory inductance plethysmography) |
| 4 | Belly breathing band | Second channel; chest vs. belly motion separates real breaths from torso twisting |
| 5 | Skin temperature sensor | Combined with heart rate to estimate heat strain |
| 6 | Open 3D-mesh side panels + spine channel | Ventilation zones with no sensors |
| 7 | Silicone grip chest band | Holds the electrodes against the skin during sprints and jumps |
| 8 | Stretchable conductive traces | Carry signals from the front sensors, over the shoulders, to the pod |
| 9 | Snap-in sensor pod (70 × 40 × 13 mm target) | Holds the ECG chip, breathing reader, motion sensor, Bluetooth 5 processor, flash and battery. Sits between the shoulder blades and snaps out for washing |

## Design targets (not tested values)

- Vest + pod ≤ 160 g
- Battery 6 h+
- Electrodes last 50 washes
- Live data to a sideline tablet over Bluetooth 5, with a full log on the pod

## AI condition check (software, not in the 3D model)

1. **Signal-quality model** (in the pod): drops stretches of ECG and breathing data ruined by movement.
2. **Personal baseline model**: learns each athlete's normal resting HRV, resting HR, breathing rate and heart-rate recovery.
3. **Readiness model**: combines a 2-minute check-in, workload and a short self-report into a green / yellow / red status, and shows its reasons.

HRV is scored as RMSSD:

$$\mathrm{RMSSD}=\sqrt{\frac{1}{N-1}\sum_{i=1}^{N-1}\left(RR_{i+1}-RR_i\right)^2}$$

## Known limits

- HRV is only scored while the athlete is still, because exercise lowers HRV on its own.
- Heart-rate-based core-temperature estimates miss many of the hottest cases. The heat flag means "check this athlete", not "safe".
- Dry textile electrodes get noisy during hard trunk twisting.
- This is a concept model, not a medical device and not a sewing pattern.

## Rebuild the model

```bash
pip install -r requirements.txt
python model/build_vest.py      # writes assets/vest.glb and assets/vest.stl
```

All geometry comes from math in `model/build_vest.py`. Change the constants at the top (height, armhole depth, neckline) to resize it.

Axes: X = left/right, Y = up, Z = forward. Units: meters (size-M torso).
