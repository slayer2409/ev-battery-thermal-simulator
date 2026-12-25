# EV battery thermal simulator with digital twin calibration

A physics-based simulator of an Indian e-scooter battery pack. It can be calibrated to a scooter's temperature log. **It has not yet been compared with a real scooter, so it is not a validated digital twin.** `demo.mp4` shows the dashboard, or open `web/index.html` in a browser.

![Dashboard](docs/dashboard.png)

**Question:** does an Indian e-scooter need active battery cooling?

**Answer from the model:** usually no. A finned, potted case with a lower charge limit and later charging is cheapest for 12 of the 15 city and rider pairs. A chiller is cheapest only for delivery riders (100 km a day, midday fast charge) in Delhi, Chennai and Nagpur, by Rs 240 to 810 a year. Cooling prices are estimates, so that is close to a tie. A fan is never cheapest.

## Main results

| | Hyderabad commuter | Nagpur delivery rider |
|---|---|---|
| Stock pack, charged to 100 % | Rs 12,857 a year, 6.6 years | Rs 29,045 a year, 3.6 years |
| Habits only (optimised charge limit and time) | Rs 7,798, 12.1 years | Rs 23,494, 4.9 years |
| Best passive | Rs 6,909, 14.9 years | Rs 20,914, 6.1 years |
| Best fan | Rs 7,401, 15.0 years | Rs 19,396, 7.4 years |
| Best chiller | Rs 9,630, 15.4 years | Rs 18,590, 12.0 years |

Cost = battery wear + cooling hardware over 8 years + upkeep + electricity. Life = years to 30 % capacity loss in the fastest-ageing cells.

- **Heat source:** on a commute the cells make about 8 Wh of heat a day, while the sun adds about 138 Wh (half the day in sun).
- **Cell gap:** 2 to 5 C in the stock pack, 1 to 3 C with potting, up to 8 C with a chiller, because the case stays hot while the plate cools the cells.
- **Runaway:** about 14 kJ leaves a failed cell through its wall. A second cell needs about 52 to 60 kJ in the stock pack, so wall heat alone does not spread. But about 5 kJ of vent flame landing on one neighbour would be enough, out of roughly 70 kJ. Cooling does not solve that.

## How sure is it?

Each estimate was recomputed 200 times with the uncertain inputs varied together (`twin/uncertainty.py`). Ranges cover 8 in 10 runs. The input spreads are engineering judgement.

| Better passive case, standard sizes, charged to 100 % | Battery life | Cost per year | Cheapest in |
|---|---|---|---|
| Hyderabad commuter | 7.6 years (4.9 to 12.8) | Rs 11,628 (7,697 to 17,863) | 80 % of runs |
| Nagpur delivery rider | 4.1 years (2.5 to 7.3) | Rs 26,770 (18,707 to 38,682) | 28 % of runs, fan 42 %, chiller 30 % |

So the passive case is a firm choice for commuters in cooler cities, and no method is a firm choice for Nagpur delivery riders.

## When does a chiller pay?

Against the best passive case, for a delivery rider with half the day in sun, at an assumed chiller price of Rs 11,875 (`twin/breakeven.py`): from about 69 km a day in Nagpur, 70 in Chennai, 82 in Delhi, 122 in Hyderabad, and never up to 140 km in Bengaluru. The Nagpur figure is loose: the middle of 160 runs is 67 km, one in ten is 20 km or less, and in 19 % the chiller never pays.

## Validate it on a real scooter

1. Match the pack in `params.json` to the scooter.
2. Log at least one full day, two if possible: `time_s, current_a, ambient_c, cell_c`, and `speed_kmh` and `sun` (0 to 1) if you have them. Current is for the whole pack, positive when discharging.
3. Run `python -m twin.validate log.csv`, then `python web/build.py`. The errors appear on the dashboard's Validation tab.

It fits three parameters to the first 60 % of the log and reports bias, average, RMS and worst error on the rest. It also scores the unfitted model and a plain "same as the air" guess, so you can see whether the model adds anything. `--demo` runs it on a made-up log. Demo errors say nothing about a real scooter.

## Run it

```
pip install -r requirements.txt
python -m pytest            # 21 checks
python -m twin.study        # every city, rider and cooling option, plus sensitivity
python -m twin.optimise     # about 45 minutes on 2 cores
python -m twin.calibrate    # fit to a temperature log (demo data if no file is given)
python -m twin.uncertainty  # about 20 minutes on 2 cores
python -m twin.breakeven    # about 8 minutes
python -m twin.validate --demo
python web/build.py         # rebuild web/index.html, then open it in a browser
```

## How it works

1. **Ride:** Indian Driving Cycle speed trace and road-load equation give battery power each second.
2. **Cell:** voltage and temperature-dependent resistance of an LG M50 type 21700 cell, 14S15P, give current and I²R heat.
3. **Heat:** four nodes (outer, middle and core cells, and the case) with sun, still or moving air, and five cooling systems, stepped at 1 s.
4. **Ageing:** Schmalstieg 2014 calendar and cycle laws, over 12 typical days a year.
5. **Optimiser:** SciPy differential evolution over hardware size, thermostat, charge limit and charging time, holding a 15 % charge reserve on the record-hot day.
6. **Calibration:** least squares fits resistance, cell-to-case conductance and sun area to a logged pack temperature.
7. **Weight and upkeep:** added mass goes into the road-load equation, so it raises current, heat and electricity use. Upkeep is a yearly cost.
8. **Runaway:** `twin/runaway.py` fails one core cell in the 14 x 15 grid on the record-hot day and conducts its wall heat outwards for an hour.

All inputs are in `params.json`. `web/twin.js` is a port of `twin/model.py`; a test compares them.

## What is checked and what is assumed

- Checked: official cycle distance (3.948 km); energy use within 12 % of the Ather 450X certified range; energy balance; a hand-calculated steady ride; browser and Python agreement.
- `ageing_scale` = 0.78 makes the ageing law match one hobbyist LG M50T test (82 % left after 500 full cycles). One test is thin evidence.
- Assumed: sun-exposed area (0.04 m²), heat paths, drag and rolling resistance, cooling prices, weights and upkeep, cell-to-cell conductance (0.03 W/K per neighbour), rider schedules, constant chiller COP of 2.5. The sun area matters most, so calibrate it first.
- Runaway counts wall conduction only. Vent flame, side-wall rupture, radiation and a neighbour heating itself above about 93 C can all make it worse. It compares designs. It does not show that a pack is safe.
- Left out: resistance growth, reversible heat, current sharing between unequal cells.

## Sources

Schmalstieg et al., J. Power Sources, 2014 (ageing). batterydesign.net LG M50 page (cell). Endless Sphere LG M50T test (cycle life).
Krishi Sanskriti JBAER paper by Om Dave (drive-cycle table). Wikipedia climate tables, 1991-2020 normals (cities).
Ather 450 brochure (51.1 V, 3.7 kWh). LG M50 runaway calorimetry, J. Power Sources, 2021/22, S0378775321011411 (83.9 kJ, 17 % through the body).
Warwick 21700 thermal abuse tests (self-heating from 93 C, runaway from 131 C).
samil.in (Rs 15,000-25,000 per kWh).
