# gnc

A mini-capstone exploring navigation, spacecraft mission design, orbital mechanics, and other GNC-related topics. I have simulation tools and Jupyter notebooks that connect the math to mission analysis and visualization.

## Featured projects

- **[Voyager trajectory analysis](py-gnc/playgrounds/orbital/voyager.ipynb)** — Models Voyager 1 and 2 interplanetary transfers using Lambert solutions, numerical propagation, and planetary flyby geometry. Includes comparisons with JPL Horizons ephemerides and visualizations of the trajectories and gravity assists.
- **[Mars Courier mission design](projects/mars-courier)** — A Earth-to-Mars mission plan linking launch-window selection, Earth escape, ground-station coverage, with Mars arrival as the next phase. Built around reusable trajectory, coordinate-transformation, and plotting tools.
  - [Interplanetary transfer](projects/mars-courier/interplanetary.ipynb): porkchop plots, launch-window constraints, and transfer selection.
  - [Earth departure](projects/mars-courier/departure.ipynb): hyperbolic escape geometry, propagation, and trajectory corrections.
  - [Ground segment](projects/mars-courier/ground_segment.ipynb): ground tracks, sky plots, and visibility windows across a station network.
  - Planned extensions: Mars arrival and capture, orbital rendezvous, and descent.

## Code and validation

[Cesium](py-gnc/cesium) contains reusable orbital mechanics, guidance, navigation, and coordinate-transformation code. [Tests](py-gnc/tests) include textbook reference cases, frame-transformation round trips, and geometric consistency checks. Analyses use NumPy, SciPy, Matplotlib, and Plotly.

## Submodules
Initialize if a project is a submodule
```sh
git submodule update --init --recursive
```

<!-- 1. Estimation
   1. Filtering
      1. U-D filter
      2. Square root filter
      3. MEKF vs. EKF
   2. IMU Datasets
      1. Oxford Inertial Odometry Dataset

2. [Guidance](https://en.wikipedia.org/wiki/Guidance_system) (assuming perfect estimation)
   1. Proportional navigation
   2. Path planning
   3. Q-system (not sure how relevant this is but it is on the Wiki page)

3. Control (follow guidance assuming perfect estimation)

4. Sims (All of GNC)
   1. Might integrate some parsers
   2. Stationkeeping mini (large) project
   3. lunar lander ooo
5. Extras
   1. NMEA Parser
   2. TLE Parser
   3. Cart pendulum system but showing natural frequency too

## Data flow-ish
Measurements (from sim) -> Navigation -> Guidance -> Control -> Actuator (to sim) ->


 -->
<!-- tree -I '__pycache__|*.pyc|.git|.venv' -->


<!-- 

**Small fixes (about an hour in total)**
- [ ] **Make `Estimate` truly read-only:** use `setflags(write=False)` in `__post_init__`, drop the manual `.copy()` calls in `FlightComputer`, and change `test_returned_estimate_is_a_copy` to expect an error when writing.

**Navigation: make it realistic, one change at a time**
- [ ] **Range/az/el sensor:** add it to `csim` and give the flight computer an EKF update using your derived Jacobian. Test with Monte Carlo NEES, as for relative position.
- [ ] **Range rate (Doppler):** an optional fourth measurement. It's the first H with non-zero velocity columns. Compare velocity convergence with and without it.
- [ ] **Truth/filter mismatch:**
  - true R larger than the filter's assumed R
  - an unmodelled sensor bias
  - NEES showing the filter becoming inconsistent, then tuning Q or R to fix it

**Close the loop: guidance from the estimate**
- [ ] **Commands from `step()`:** `FlightComputer.step(t, z)` returns a `Command` (HCW two-impulse, planned from the estimate). `csim` applies it.
- [ ] **Bias test:** a constant position bias `b` should give a final miss of exactly `−Φrr(T) b`. This proves guidance acts only on the estimate.
- [ ] **Actuator errors:** add burn magnitude and pointing errors on the `csim` side.
- [ ] **Monte Carlo of docking:** the distributions of miss distance and Δv, perfect navigation against the filter. This is the headline result.

**More realistic truth**
- [ ] **Truth from `RpoTimeline`:** two-body plus J2 instead of HCW. Each step the sim converts the true states to RSW for the sensor.
- [ ] **Nonlinear `_propagate` in the flight computer:** integrate the mean nonlinearly and integrate Φ from the variational equations, which means deriving A(x) for two-body plus J2. NASA Best Practices Ch. 3.
- [ ] **Process noise:** exact discrete Q using Van Loan's method, once Q is non-zero.

**Connect to mars-courier**
- [ ] **Run the HCW terminal phase through the flight computer:** `run_rpo`'s terminal phase goes through `FlightComputer` instead of reading the truth.
- [ ] **Report:** add a navigation section to the mars-courier README with error-vs-σ plots and the docking Monte Carlo.

I'd start with the four small fixes, then "commands from `step()`" and the bias test. That closes the guidance–navigation loop with the simplest sensor, before adding sensor realism. -->