# OpenFOAM Verification Design: Trust-Region Candidates

Date: 2026-12-15. Status: DESIGN ONLY. No CFD run, no large download made
for this document (only KB-size case dictionaries and HF file metadata).

## Question

Weeks 1-7 are tabular/simulation. Optimiser candidates claim Cd
0.215-0.237; kNN proxy says 0.254-0.272. Is the proxy pessimistic, or
is the optimiser hallucinating? Only solver ground truth settles it.
This document designs that test honestly, including where it breaks.

## Feasibility verdict (read first)

1. **Exact replication of a DrivAerML run: NOT feasible here.**
   Production setup was OpenFOAM v2212 with custom UpstreamCFD
   modifications, SA-sigma DDES (scale-resolving), ANSA HeXtreme mesh
   ~160M cells/case. The uploaded `openfoam_meshes/run_N/` folders are
   16.5 GB of polyMesh each (faces file alone 9.1 GB, measured via HF
   API for run_1), and their `0/` + `system/` dictionaries are default
   ANSA export stubs, not simulation settings: verified directly,
   `momentumTransport` says laminar/turbulence off, `controlDict`
   application is `UserSolver`, deltaT 1. FluidsBench states the same.
   There is no runnable production case to download.
2. **Generating geometry for a novel parameter vector: NOT possible
   exactly.** The 16 parameters are ANSA morphing-box deformations
   (BETA-CAE proprietary). Morphing code/boxes are not public. A
   parameter vector alone does not define a car without ANSA.
3. **Nearest feasible verification: YES, two-stage.**
   Stage A: steady RANS (simpleFoam, k-omega SST) on existing
   held-out DrivAerML STL geometries, measuring RANS-vs-DDES fidelity
   gap against published Cd. Stage B: approximate candidate geometry
   by vertex-correspondence interpolation across published STLs
   (morphing preserves topology; correspondence must be verified,
   see protocol), RANS it, correct by Stage A gap. Labelled
   approximate geometry + RANS, never DDES truth.
4. **On this VM: marginal.** 4 shared vCPU (AMD EPYC), 7.8 GB RAM
   (mostly used), 139 GB free disk, Ubuntu 24.04, OpenFOAM NOT
   installed, no Docker. A half-car 3-6M-cell RANS case is plausible
   (hours per case); 15M+ cells will likely OOM or take days.
   Cloud/HPC or Kartikey's laptop would change this materially.

## Verified facts used

- DrivAerML: 484 public runs, CC BY-SA 4.0, HF `neashton/drivaerml`.
  Per run: STL ~135-142 MB (run_1 measured 142,385,186 B), STEP
  ~277 MB (run_1), boundary VTP ~660 MB, volume ~49 GB. Download
  STL only, never volume.
- Operating point fixed: U = 38.889 m/s, nu ~1.507e-5, Re_wheelbase
  ~7.19e6, zero yaw, static wheels, sealed cooling, detailed
  underbody. Reference area ~2.17 m2 (per-run geo_ref_i.csv is
  authoritative; constref table exists for fixed reference).
- 16 morph parameters (mm, pitch deg): Vehicle_Length -150..+200,
  Width -100..+100, Height -100..+100, Front_Overhang -150..+100,
  Front_Planview -75..+75, Hood_Angle -50..+50, Approach_Angle
  -40..+30, Windscreen_Angle -150..+150, Greenhouse_Tapering
  -100..+100, Backlight_Angle -100..+200, Decklid_Height -50..+50,
  Rearend_Tapering -90..+70, Rear_Overhang -150..+100,
  Rear_Diffusor_Angle -50..+50, Ride_Height -50..+50,
  Pitch -1..+1. Local `data/geo_parameters_all.csv` confirmed.
- Published RANS precedents on DrivAer-class geometry: snappyHexMesh
  half-car ~15M cells, SA/k-omega SST wall functions, cost order
  100 CPU-hours/case at that size; NVIDIA DrivAerML run_4 URANS
  16.7M cells (grid study 8/16.7/27M), inlet k=0.24, omega=1.78,
  slip sides/top, ground no-slip aft of x=-2.339 m datum.
  Gradient Dynamics RANS mesh study 5.2/14/23M cells on runs
  1/166/402 (proprietary solver, different inlet 60 m/s, do not
  copy conditions).

## Pre-registered protocol

Freeze before any result: candidate list, run selection, mesh sizes,
convergence bars, gap correction formula, success/fail criteria below.
No threshold moves after seeing Cd values.

### Stage A: fidelity-gap calibration (existing geometry, do first)

A1. Select 6 held-out runs spanning Cd range from local tables:
    lowest-Cd run, highest-Cd run, median, one low_drag test, one
    high_drag test, one rear_separation test. Record run IDs + true
    Cd (constref) in protocol file before download.
A2. Download STL only (~135 MB each, ~0.8 GB total). Verify watertight,
    units (expect metres; STEP is mm, STL check bounding box:
    length ~4.6 m, width ~1.85 m, height ~1.45 m), symmetry about y=0.
A3. Half-car domain (symmetry plane), blockMesh + snappyHexMesh,
    3 mesh levels on ONE run first: ~1.5M / 3M / 6M cells.
    Domain: x -8..+18 m rel. nose datum, y 0..7, z 0..6 (blockage
    <1%). Refinement boxes wake + underbody, surface level to
    ~8-16 mm near body, 5-7 prism layers, first layer for y+ 30-100
    wall-function SST. Decimate STL to ~1-2M triangles first if
    snappy struggles (record decimation error).
A4. simpleFoam steady RANS, k-omega SST, U inlet 38.889 m/s,
    k 0.24, omega 1.78 (NVIDIA precedent), outlet p=0 inletOutlet,
    sides/top slip, ground moving wall 38.889 m/s OR no-slip aft
    section matching dataset convention: pick moving-wall, record
    choice, it is a known gap source. Wheels static no-slip
    (matches dataset). nu 1.507e-5. forceCoeffs with per-run
    Aref from geo_ref, lRef wheelbase, rho 1.225, magUInf 38.889.
A5. Convergence: residuals p <1e-4, U/k/omega <1e-5, Cd drift
    <0.001 over last 500 iterations, max 4000 iterations.
    Report Cd mean last 500, not final iteration.
A6. Mesh convergence on the 3-level run: require |Cd_6M - Cd_3M|
    < 0.005 to proceed at 3-6M; else escalate mesh or stop and
    report infeasible at VM scale.
A7. Fidelity gap: gap_i = Cd_RANS_i - Cd_DDES_i over 6 runs.
    Report mean, sd, range, correlation with Cd level. Pre-declared:
    if sd > 0.010, RANS cannot resolve candidate gaps of interest
    (0.017-0.042) reliably; Stage B verdict limited to loud
    hallucinations only (gap > 0.03). If |mean| large but sd small,
    constant correction is legitimate.

### Stage B: candidate verification (approximate geometry)

B1. Correspondence check: download STLs of 3 runs, compare triangle
    count and vertex ordering. Morphing preserves topology, so
    identical connectivity is plausible but MUST be verified.
    If ordering differs, Stage B geometry = nearest real design
    only (no interpolation), and candidate claim stays unverified.
B2. Morph model: linear regression / RBF from 16 params to vertex
    displacements using 20-40 STLs (2.7-5.4 GB download, decimated
    common mesh preferred). Validate leave-one-out: reconstruct a
    held run's STL, report mean/max vertex error and frontal-area
    error. Bar: mean error < 5 mm, area error < 0.5%, else stop.
B3. Candidate selection frozen: poly2 naive best (claimed ~0.215),
    HGB trust best (claimed ~0.237), Week 7 regenerative best
    (proxy 0.2534), one neighbour-ordered VERIFY candidate.
    Generate STL per candidate via morph model, watertight check,
    self-intersection check, frontal area recorded.
B4. RANS identical setup to Stage A medium mesh. Corrected estimate:
    Cd_est = Cd_RANS - mean_gap_A, uncertainty = sd_gap_A plus
    morph-model area error propagated. Report interval, not point.
B5. Verdict per candidate, pre-declared:
    - Hallucination confirmed: Cd_est - claimed > 0.010 and
      interval excludes claimed.
    - Proxy pessimism confirmed: Cd_est within 0.010 of claimed.
    - Inconclusive: interval overlaps both. Say so, do not spin.

### Success / fail of the whole exercise

- PASS: Stage A sd_gap <= 0.010, mesh convergence met, at least
  loud candidate (poly2) verdict decisive.
- PARTIAL: Stage A done, Stage B blocked by correspondence/morph
  error. Publish fidelity gap; candidate claims remain unverified,
  routing policy unchanged.
- FAIL: mesh cannot converge on VM resources, or sd_gap > 0.015.
  Then solver verification needs HPC/cloud budget; state cost.

## Runtime and cost estimate (honest ranges)

- Install: OpenFOAM v2212/v2406 via apt repo or source; ~1-2 GB,
  30-60 min setup, version differences vs v2212 noted (RANS setup
  is our own, exact version not critical, record it).
- Meshing snappyHexMesh 3-6M half-car: 20-90 min/case on 4 vCPU,
  RAM peak 4-8 GB (risk on this VM; run one case at a time,
  close other work, swap will thrash).
- simpleFoam 3M cells, 3000 iter, 4 cores: roughly 4-12 h/case.
  6M: 10-30 h/case. Stage A 6 runs + mesh study 2 extra:
  ~2-5 days wall on this VM. Stage B 4 candidates + morph STLs:
  +1-3 days. Total ~1 week VM time, near-zero cash.
- Cloud alternative: 32-core spot instance cuts solve to ~1-2 h/case;
  order $20-80 total compute at spot rates (estimate, verify price
  before committing, Kartikey approval required for spend).
- HPC/DDES replication: not costed, not feasible solo; 160M-cell
  DDES is thousands of CPU-hours/case class.

## Exact commands (Stage A skeleton, adapt paths)

```bash
# install (Ubuntu 24.04, OpenCFD repo; verify current instructions)
curl -s https://dl.openfoam.com/add-debian-repo.sh | sudo bash
sudo apt-get install -y openfoam2406-default
source /usr/lib/openfoam/openfoam2406/etc/bashrc

# download ONE STL only (example run_1; use protocol run IDs)
hf download neashton/drivaerml run_1/drivaer_1.stl \
  --repo-type dataset --local-dir ~/workspace/trust-region/cfd/data

# case skeleton per run: constant/triSurface/drivaer.stl (half, y>=0)
blockMesh
surfaceFeatureExtract
snappyHexMesh -overwrite
checkMesh -allTopology -allGeometry
decomposePar -force
mpirun -np 4 simpleFoam -parallel
reconstructPar -latestTime
# Cd from postProcessing/forceCoeffs/0/coefficient.dat, mean last 500
```

Dictionaries to author: blockMeshDict, snappyHexMeshDict,
surfaceFeatureExtractDict, controlDict (simpleFoam, forceCoeffs
function object), fvSchemes (bounded linearUpwind), fvSolution
(SIMPLE, GAMG p, smoothSolver U/k/omega), decomposeParDict (scotch,
4), 0/U p k omega nut with wall functions (nutkWallFunction,
kqRWallFunction, omegaWallFunction), constant/transportProperties
(nu 1.507e-5), constant/turbulenceProperties (RAS kOmegaSST).

## Blockers and risks

1. ANSA morphing proprietary: novel geometry exact generation
   impossible; interpolation approximation is the ceiling.
2. Production case dictionaries absent/stub; DDES replication out.
3. VM RAM 7.8 GB mostly used: snappyHexMesh on 142 MB STL may OOM;
   decimation + half-car mandatory, monitor free RAM first.
4. STL quality: detailed underbody, mirrors, door handles; snappy
   may produce illegal cells; checkMesh bars pre-declared
   (max non-orthogonality < 70, no negative volumes).
5. RANS separated-flow bias: rear_separation designs exactly where
   SST steady RANS is weakest; gap sd may fail bar. That result is
   still publishable and directly relevant to routing design.
6. Ground/wheel convention mismatch vs dataset adds systematic gap;
   constant part absorbed by Stage A correction, variable part is
   sd_gap and cannot be hidden.
7. Licence: CC BY-SA attribution on all derived geometry/results;
   redistributed morph STLs share-alike.

## Recommendation

Do Stage A first, one run, three meshes, before committing a week.
That single mesh-convergence + gap point decides whether VM-scale
RANS can judge these candidates at all. If it passes, Stage A full
6 runs, then Stage B. If RAM/time blocks, same protocol on cloud
32-core is the fallback, spend approval first.
