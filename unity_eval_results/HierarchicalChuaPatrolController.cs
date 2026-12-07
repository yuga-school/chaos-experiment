using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEngine;
using UnityEngine.Rendering.Universal;
using toio;
using toio.Simulator;

namespace ChuaPatrolEval
{
    public enum EvalCondition
    {
        TheoreticalRef = 0,
        UnityKanayamaSync = 1,
        UnityKanayamaAsync = 2,
        UnityOpenLoop = 3,
        UnityKanayamaCollision = 4
    }

    public class HierarchicalChuaPatrolController : MonoBehaviour
    {
        // ======== Exact toio Physical Constants (identical to BasicScene.cs / Mat.cs) ========
        public const float DotPerM = 411f / 0.560f;                                 // ~733.9286 dots/m
        public const float VDotOverU = 4.3f * Mathf.PI * 0.0125f / 60f * DotPerM;   // ~2.0659 (dots/s)/u
        public const float TireWidthDot = 0.0266f * DotPerM;                        // ~19.5225 dots
        public const float UnifiedMatScale = 15.0f;                                 // 15 dots = 1 unit
        public const float CellSizeUnits = 6.0f;                                    // 1 cell = 90 dots = 6.0 unit (~122.63 mm)
        public const float MmPerCell = (CellSizeUnits * UnifiedMatScale / DotPerM) * 1000f; // 122.6277 mm

        // ======== Chua Circuit & 4-Stage Hierarchical Parameters ========
        private const float ChuaAlpha = 15.6f;
        private const float ChuaBeta = 28.0f;
        private const float ChuaM0 = -1.143f;
        private const float ChuaM1 = -0.714f;
        private const float ScaleGain = 0.80f;
        private const float BaseTimeScale = 0.40f;     // dt_chua = 0.02 * 0.40 = 0.008
        private const float FixedDtPhys = 0.02f;       // 50 Hz
        private const float FixedDtNorm = FixedDtPhys * BaseTimeScale; // 0.008 s
        private const int NumStages = 4;
        private const int NumRobots = 4;
        private const int NumCells = 16;

        private const int PoolBurnIn = 2000;
        private const int PoolSize = 60000;
        private const int TotalSteps = 5000;
        private const int TransientSteps = 400;
        private const int EvalSteps = TotalSteps - TransientSteps; // 4600

        private static readonly int[] StageAxis = { 0, 1, 0, 1 }; // 0=X (0 deg), 1=Y (90 deg)
        private static readonly int[] StageBitLevel = { 0, 0, 1, 1 };
        private static readonly float[] StageScale = { 1.0f, 1.0f, 2.0f, 2.0f };
        private static readonly float[] StageSpeed =
        {
            1.0f,
            1.0f / 1.30f,
            1.0f / (1.30f * 1.30f),
            1.0f / (1.30f * 1.30f * 1.30f)
        };
        private static readonly float[] StageVWeight =
        {
            1.0f,
            1.0f / 1.5f,
            1.0f / (1.5f * 1.5f),
            1.0f / (1.5f * 1.5f * 1.5f)
        };

        // Polarity matrix p[L, r] in {-1, +1}
        private float[,] polarity = new float[NumStages, NumRobots];

        // Pre-integrated single-Chua pool (60,000 points)
        private Vector3[] chuaPool;

        // ======== Inspector / CLI Configurable Parameters ========
        [Header("=== Kanayama Controller Gains (Chapter 2 Baseline) ===")]
        public float gainKx = 0.5f;
        public float gainKy = 0.1f;
        public float gainKtheta = 0.5f;

        [Header("=== Experiment Settings ===")]
        public int startSeed = 100;
        public int endSeed = 139;
        public string outputDir = "unity_eval_results";

        // Internal references
        private CubeManager cubeManager;
        private Cube[] cubes = new Cube[NumRobots];
        private CubeSimulator[] simCubes = new CubeSimulator[NumRobots];
        private Rigidbody[] simBodies = new Rigidbody[NumRobots];
        private Collider[][] simColliders = new Collider[NumRobots][];
        private CubeContactTracker[] contactTrackers = new CubeContactTracker[NumRobots];
        private Mat matObj;

        // State for current trial
        private Vector3[,] chuaState = new Vector3[NumStages, NumRobots];
        private Vector3[,] k1 = new Vector3[NumStages, NumRobots];
        private Vector3[,] k2 = new Vector3[NumStages, NumRobots];
        private Vector3[,] k3 = new Vector3[NumStages, NumRobots];
        private Vector3[,] k4 = new Vector3[NumStages, NumRobots];
        private Vector3[,] tmpState = new Vector3[NumStages, NumRobots];
        private Vector3[,] nextDeriv = new Vector3[NumStages, NumRobots];

        // Mode flags parsed from CLI
        private string runMode = "batch"; // "batch", "screenshot", "interactive"
        private int screenshotSeed = 100;

        // Seed 100 time-series buffer across conditions
        private class Seed100StepData
        {
            public float[] refGx = new float[NumRobots];
            public float[] refGy = new float[NumRobots];
            public float[] kanGx = new float[NumRobots];
            public float[] kanGy = new float[NumRobots];
            public float[] kanErrMm = new float[NumRobots];
            public int[] kanUL = new int[NumRobots];
            public int[] kanUR = new int[NumRobots];
            public float[] olGx = new float[NumRobots];
            public float[] olGy = new float[NumRobots];
            public float[] olErrMm = new float[NumRobots];
            public int[] olUL = new int[NumRobots];
            public int[] olUR = new int[NumRobots];
            public float[] colGx = new float[NumRobots];
            public float[] colGy = new float[NumRobots];
            public float[] colErrMm = new float[NumRobots];
        }
        private Seed100StepData[] seed100Log;

        // Screenshot visualization objects
        private static readonly Color[] RobotColors =
        {
            new Color(0.05f, 0.45f, 0.95f, 1.0f), // Robot 0: Vivid Blue
            new Color(0.92f, 0.28f, 0.12f, 1.0f), // Robot 1: Vermilion Red
            new Color(0.05f, 0.68f, 0.30f, 1.0f), // Robot 2: Emerald Green
            new Color(0.62f, 0.18f, 0.85f, 1.0f)  // Robot 3: Royal Purple
        };
        private List<GameObject> visualObjects = new List<GameObject>();

        // ======== Initialization ========
        private void ParseCommandLineArgs()
        {
            string[] args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i] == "--mode" && i + 1 < args.Length)
                    runMode = args[++i].ToLowerInvariant();
                else if (args[i] == "--start-seed" && i + 1 < args.Length)
                    int.TryParse(args[++i], out startSeed);
                else if (args[i] == "--end-seed" && i + 1 < args.Length)
                    int.TryParse(args[++i], out endSeed);
                else if (args[i] == "--seed" && i + 1 < args.Length)
                    int.TryParse(args[++i], out screenshotSeed);
                else if (args[i] == "--out" && i + 1 < args.Length)
                    outputDir = args[++i];
                else if (args[i] == "--kx" && i + 1 < args.Length)
                    float.TryParse(args[++i], NumberStyles.Float, CultureInfo.InvariantCulture, out gainKx);
                else if (args[i] == "--ky" && i + 1 < args.Length)
                    float.TryParse(args[++i], NumberStyles.Float, CultureInfo.InvariantCulture, out gainKy);
                else if (args[i] == "--ktheta" && i + 1 < args.Length)
                    float.TryParse(args[++i], NumberStyles.Float, CultureInfo.InvariantCulture, out gainKtheta);
            }
        }

        private void InitPolarityMatrix()
        {
            for (int r = 0; r < NumRobots; r++)
            {
                int cx = r % 4;
                int cy = (r + (r / 4)) % 4;
                for (int L = 0; L < NumStages; L++)
                {
                    int bit = (StageAxis[L] == 0)
                        ? ((cx >> StageBitLevel[L]) & 1)
                        : ((cy >> StageBitLevel[L]) & 1);
                    polarity[L, r] = (bit == 1) ? 1.0f : -1.0f;
                }
            }
        }

        private void BuildChuaInitialPool()
        {
            chuaPool = new Vector3[PoolSize];
            Vector3 s = new Vector3(0.7f, 0.0f, 0.0f);
            float dt = FixedDtNorm;
            for (int i = 0; i < PoolBurnIn; i++)
            {
                s = SingleChuaRK4Step(s, dt);
            }
            for (int i = 0; i < PoolSize; i++)
            {
                chuaPool[i] = s;
                s = SingleChuaRK4Step(s, dt);
            }
        }

        private static Vector3 ChuaDeriv(Vector3 s)
        {
            float x = s.x;
            float y = s.y;
            float z = s.z;
            float g = ChuaM1 * x + 0.5f * (ChuaM0 - ChuaM1) * (Mathf.Abs(x + 1.0f) - Mathf.Abs(x - 1.0f));
            float dx = ChuaAlpha * (y - x - g);
            float dy = x - y + z;
            float dz = -ChuaBeta * y;
            return new Vector3(dx, dy, dz);
        }

        private static Vector3 SingleChuaRK4Step(Vector3 s, float dt)
        {
            Vector3 d1 = ChuaDeriv(s);
            Vector3 d2 = ChuaDeriv(s + 0.5f * dt * d1);
            Vector3 d3 = ChuaDeriv(s + 0.5f * dt * d2);
            Vector3 d4 = ChuaDeriv(s + dt * d3);
            return s + (dt / 6.0f) * (d1 + 2.0f * d2 + 2.0f * d3 + d4);
        }

        private void ComputeCoupledDerivatives(Vector3[,] state, Vector3[,] derivOut, float kSync)
        {
            for (int L = 0; L < NumStages; L++)
            {
                Vector3 sRef = Vector3.zero;
                for (int r = 0; r < NumRobots; r++)
                {
                    sRef += polarity[L, r] * state[L, r];
                }
                sRef *= 0.25f;

                float spd = StageSpeed[L];
                for (int r = 0; r < NumRobots; r++)
                {
                    Vector3 f = ChuaDeriv(state[L, r]);
                    Vector3 sync = kSync * (polarity[L, r] * sRef - state[L, r]);
                    derivOut[L, r] = spd * (f + sync);
                }
            }
        }

        private void StepCoupledChuaRK4(float kSync)
        {
            float dt = FixedDtNorm;
            ComputeCoupledDerivatives(chuaState, k1, kSync);
            for (int L = 0; L < NumStages; L++)
                for (int r = 0; r < NumRobots; r++)
                    tmpState[L, r] = chuaState[L, r] + 0.5f * dt * k1[L, r];

            ComputeCoupledDerivatives(tmpState, k2, kSync);
            for (int L = 0; L < NumStages; L++)
                for (int r = 0; r < NumRobots; r++)
                    tmpState[L, r] = chuaState[L, r] + 0.5f * dt * k2[L, r];

            ComputeCoupledDerivatives(tmpState, k3, kSync);
            for (int L = 0; L < NumStages; L++)
                for (int r = 0; r < NumRobots; r++)
                    tmpState[L, r] = chuaState[L, r] + dt * k3[L, r];

            ComputeCoupledDerivatives(tmpState, k4, kSync);
            for (int L = 0; L < NumStages; L++)
                for (int r = 0; r < NumRobots; r++)
                    chuaState[L, r] += (dt / 6.0f) * (k1[L, r] + 2.0f * k2[L, r] + 2.0f * k3[L, r] + k4[L, r]);
        }

        private void ComputeGridPosAndVel(Vector3[,] state, Vector3[,] derivNorm, int r,
            out float gx, out float gy, out float vxUnit, out float vyUnit)
        {
            float rawX = 2.0f;
            float rawY = 2.0f;
            float dRawX = 0.0f;
            float dRawY = 0.0f;

            for (int L = 0; L < NumStages; L++)
            {
                float u = (state[L, r].x / 3.0f) * ScaleGain;
                float v = (state[L, r].y * 0.55f) * ScaleGain;
                float du = (derivNorm[L, r].x / 3.0f) * ScaleGain;
                float dv = (derivNorm[L, r].y * 0.55f) * ScaleGain;

                if (StageAxis[L] == 0)
                {
                    rawX += StageScale[L] * u;
                    rawY += StageScale[L] * v * StageVWeight[L];
                    dRawX += StageScale[L] * du;
                    dRawY += StageScale[L] * dv * StageVWeight[L];
                }
                else
                {
                    rawX += -StageScale[L] * v * StageVWeight[L];
                    rawY += StageScale[L] * u;
                    dRawX += -StageScale[L] * dv * StageVWeight[L];
                    dRawY += StageScale[L] * du;
                }
            }

            gx = Mathf.Clamp(rawX, 0.01f, 3.99f);
            gy = Mathf.Clamp(rawY, 0.01f, 3.99f);

            // Physical velocity in simulator units/s:
            // X_ref = CellSizeUnits * (gx - 2.0), d/dt_phys = BaseTimeScale * d/dt_norm
            float scaleVel = CellSizeUnits * BaseTimeScale;
            vxUnit = (rawX > 0.01f && rawX < 3.99f) ? (dRawX * scaleVel) : 0.0f;
            vyUnit = (rawY > 0.01f && rawY < 3.99f) ? (dRawY * scaleVel) : 0.0f;
        }

        private static float WrapToPi(float angle)
        {
            return Mathf.Repeat(angle + Mathf.PI, 2f * Mathf.PI) - Mathf.PI;
        }

        private static Vector3 GridToWorld(float gx, float gy, float heightY)
        {
            float xUnit = CellSizeUnits * (gx - 2.0f);
            float yUnit = CellSizeUnits * (gy - 2.0f);
            float wx = xUnit * UnifiedMatScale / DotPerM;
            float wz = yUnit * UnifiedMatScale / DotPerM;
            return new Vector3(wx, heightY, wz);
        }

        private static int GridToCell1Based(float gx, float gy)
        {
            int col = Mathf.Clamp(Mathf.FloorToInt(gx) + 1, 1, 4);
            int row = Mathf.Clamp(Mathf.FloorToInt(gy) + 1, 1, 4);
            return (row - 1) * 4 + col; // 1..16
        }

        // ======== Startup & Orchestration ========
        private async void Start()
        {
            ParseCommandLineArgs();
            InitPolarityMatrix();
            BuildChuaInitialPool();

            // Exact 50 Hz fixed step with zero real-time wait for batch execution
            Application.runInBackground = true;
            QualitySettings.vSyncCount = 0;
            Application.targetFrameRate = -1;
            Time.fixedDeltaTime = FixedDtPhys;
            Time.timeScale = 1.0f;

            // Ensure Stage is at scale 1.0 and TargetPole is disabled
            var stage = FindFirstObjectByType<Stage>();
            if (stage != null)
            {
                stage.transform.localScale = Vector3.one;
                stage.transform.position = Vector3.zero;
                var pole = stage.transform.Find("TargetPole");
                if (pole != null) pole.gameObject.SetActive(false);
            }
            matObj = FindFirstObjectByType<Mat>();
            if (matObj != null)
            {
                matObj.matType = Mat.MatType.toio_collection_front;
            }

            // Locate or instantiate 4 CubeSimulator instances named cube_0 .. cube_3
            var foundSims = FindObjectsByType<CubeSimulator>(FindObjectsSortMode.None)
                .OrderBy(c => c.gameObject.name, StringComparer.Ordinal)
                .ToList();

            if (foundSims.Count == 0)
            {
                Debug.LogError("[ChuaEval] No CubeSimulator found in scene!");
                Application.Quit(1);
                return;
            }

            while (foundSims.Count < NumRobots)
            {
                GameObject clone = Instantiate(foundSims[0].gameObject);
                clone.name = $"cube_{foundSims.Count}";
                foundSims.Add(clone.GetComponent<CubeSimulator>());
            }

            // Place cubes cleanly separated on mat during initial connection
            Vector2[] initSpots =
            {
                new Vector2(1.0f, 1.0f),
                new Vector2(3.0f, 1.0f),
                new Vector2(1.0f, 3.0f),
                new Vector2(3.0f, 3.0f)
            };

            for (int r = 0; r < NumRobots; r++)
            {
                foundSims[r].gameObject.name = $"cube_{r}";
                foundSims[r].transform.position = GridToWorld(initSpots[r].x, initSpots[r].y, 0.0f);
                foundSims[r].transform.rotation = Quaternion.Euler(0f, 90f, 0f);
                simCubes[r] = foundSims[r];
                simBodies[r] = foundSims[r].GetComponent<Rigidbody>();
                simColliders[r] = foundSims[r].GetComponentsInChildren<Collider>();
                var tracker = foundSims[r].GetComponent<CubeContactTracker>();
                if (tracker == null) tracker = foundSims[r].gameObject.AddComponent<CubeContactTracker>();
                tracker.robotId = r;
                tracker.countingEnabled = false;
                contactTrackers[r] = tracker;
            }

            SetCubeCollisionIgnored(true);

            // Wait briefly for CubeSimulator.Start and renderedFrameCount > 4
            for (int f = 0; f < 10; f++)
            {
                await Cysharp.Threading.Tasks.UniTask.Yield();
            }

            cubeManager = new CubeManager(ConnectType.Simulator);
            await cubeManager.MultiConnect(NumRobots);

            if (cubeManager.cubes.Count < NumRobots)
            {
                Debug.LogError($"[ChuaEval] Only connected {cubeManager.cubes.Count}/{NumRobots} cubes!");
                Application.Quit(2);
                return;
            }

            // Map connected cubes strictly by cube_0 .. cube_3
            for (int r = 0; r < NumRobots; r++)
            {
                string expected = $"cube_{r}";
                cubes[r] = cubeManager.cubes.FirstOrDefault(c => c.localName == expected);
                if (cubes[r] == null)
                {
                    Debug.LogError($"[ChuaEval] Could not find connected cube named {expected}");
                    Application.Quit(3);
                    return;
                }
            }

            Debug.Log($"[ChuaEval] Connected {NumRobots} cubes. Mode={runMode}, Gains=({gainKx},{gainKy},{gainKtheta})");

            // Switch to deterministic 50 Hz step-locked frame advancement:
            // Every rendered frame = 1 FixedUpdate (0.02s) + 1 Update (CubeOrderBalancer & WaitForSeconds exact!)
            Time.captureDeltaTime = FixedDtPhys;

            if (runMode == "screenshot")
            {
                StartCoroutine(RunScreenshotCaptureCoroutine());
            }
            else
            {
                StartCoroutine(RunBatchEvaluationCoroutine());
            }
        }

        private void SetCubeCollisionIgnored(bool ignore)
        {
            for (int i = 0; i < NumRobots; i++)
            {
                for (int j = i + 1; j < NumRobots; j++)
                {
                    foreach (var ci in simColliders[i])
                    {
                        foreach (var cj in simColliders[j])
                        {
                            Physics.IgnoreCollision(ci, cj, ignore);
                        }
                    }
                }
            }
        }

        // ======== Deterministic Initial Conditions for a Given Seed ========
        private void GenerateSeedInitialConditions(int seed,
            out Vector3[,] initChua, out float[] initGridX, out float[] initGridY, out float[] initTheta)
        {
            var rng = new System.Random(seed);
            initChua = new Vector3[NumStages, NumRobots];
            for (int L = 0; L < NumStages; L++)
            {
                for (int r = 0; r < NumRobots; r++)
                {
                    int idx = rng.Next(0, PoolSize);
                    initChua[L, r] = chuaPool[idx];
                }
            }

            // Compute initial target grid coordinates from initChua
            Vector3[,] zeroD = new Vector3[NumStages, NumRobots];
            initGridX = new float[NumRobots];
            initGridY = new float[NumRobots];
            initTheta = new float[NumRobots];

            for (int r = 0; r < NumRobots; r++)
            {
                ComputeGridPosAndVel(initChua, zeroD, r, out float gx0, out float gy0, out _, out _);
                float offX = (float)(rng.NextDouble() * 0.5 - 0.25); // [-0.25, +0.25] cell
                float offY = (float)(rng.NextDouble() * 0.5 - 0.25);
                initGridX[r] = Mathf.Clamp(gx0 + offX, 0.15f, 3.85f);
                initGridY[r] = Mathf.Clamp(gy0 + offY, 0.15f, 3.85f);
                initTheta[r] = (float)(rng.NextDouble() * 2.0 * Math.PI - Math.PI); // Uniform(-pi, pi)
            }
        }

        // ======== Reset Cubes Cleanly Between Trials ========
        private IEnumerator ResetCubesForTrial(float[] initGridX, float[] initGridY, float[] initTheta, bool ignoreCollision)
        {
            // 1. Freeze motors & cancel any pending DelayCommand coroutines
            for (int r = 0; r < NumRobots; r++)
            {
                contactTrackers[r].countingEnabled = false;
                contactTrackers[r].ResetCount();
                simCubes[r].forceStop = true;
                simCubes[r].StopAllCoroutines();
                if (CubeOrderBalancer.Instance.cubeTable.ContainsKey(cubes[r]))
                {
                    CubeOrderBalancer.Instance.ClearOrder(cubes[r]);
                }
            }

            // Disable cube-to-cube collision during placement so teleportation never explodes physics
            SetCubeCollisionIgnored(true);

            // Wait 8 FixedUpdates (0.16s > motor duration 0.10s) so MotorScheduler clears active motorTimeCmd
            for (int s = 0; s < 8; s++)
            {
                yield return new WaitForFixedUpdate();
            }

            // 2. Teleport cubes to exact initial grid pose and zero velocities
            for (int r = 0; r < NumRobots; r++)
            {
                Vector3 pos = GridToWorld(initGridX[r], initGridY[r], 0.0f);
                // Right-handed theta -> Mat deg -> Unity eulerAngles.y
                // theta = -matDeg * Deg2Rad => matDeg = -theta * Rad2Deg
                // Mat.MatDeg2UnityDeg: unityDeg = (matDeg + 90) % 360
                float matDeg = -initTheta[r] * Mathf.Rad2Deg;
                float unityDeg = Mathf.Repeat(matDeg + 90f, 360f);

                simCubes[r].transform.position = pos;
                simCubes[r].transform.rotation = Quaternion.Euler(0f, unityDeg, 0f);
                simBodies[r].linearVelocity = Vector3.zero;
                simBodies[r].angularVelocity = Vector3.zero;
            }
            Physics.SyncTransforms();

            // 3. Release forceStop, wait 3 FixedUpdates for IDSensor to update cube.x, cube.y, cube.angle
            for (int r = 0; r < NumRobots; r++)
            {
                simCubes[r].forceStop = false;
            }

            for (int s = 0; s < 3; s++)
            {
                yield return new WaitForFixedUpdate();
            }

            // Verify mat recognition
            int safetyWait = 0;
            while (safetyWait < 20)
            {
                bool allValid = true;
                for (int r = 0; r < NumRobots; r++)
                {
                    if (!cubes[r].isGrounded || cubes[r].x < 45 || cubes[r].x > 455)
                    {
                        allValid = false;
                        break;
                    }
                }
                if (allValid) break;
                yield return new WaitForFixedUpdate();
                safetyWait++;
            }

            // 4. Apply target collision policy
            SetCubeCollisionIgnored(ignoreCollision);
            for (int r = 0; r < NumRobots; r++)
            {
                contactTrackers[r].ResetCount();
            }
        }

        // ======== Trial Metrics Struct ========
        private struct TrialResult
        {
            public EvalCondition condition;
            public int seed;
            public double rmseCell;
            public double rmseMm;
            public double maxErrMm;
            public double motorSatPct;
            public double muINorm;
            public double muIPhys;
            public double varINorm;
            public double varIPhys;
            public double varCellNorm;
            public double varCellPhys;
            public double tauMaxNorm;
            public double tauMaxPhys;
            public double overlapPct;
            public double coveragePct;
            public double oobPct;
            public double offMatPct;
            public int physContactsEval;
            public int physContactsTotal;
            public double minDistMm;
            public double[] cellMeanNorm;
        }

        // ======== Execute One Trial (Either Theoretical or Full Unity Physics) ========
        private IEnumerator RunSingleTrial(EvalCondition cond, int seed, Action<TrialResult> onComplete,
            List<Vector3>[] recordRefTrails = null, List<Vector3>[] recordRobTrails = null)
        {
            GenerateSeedInitialConditions(seed, out var initChua, out var initGridX, out var initGridY, out var initTheta);
            for (int L = 0; L < NumStages; L++)
                for (int r = 0; r < NumRobots; r++)
                    chuaState[L, r] = initChua[L, r];

            bool isTheoretical = (cond == EvalCondition.TheoreticalRef);
            bool isOpenLoop = (cond == EvalCondition.UnityOpenLoop);
            bool ignoreCollision = (cond != EvalCondition.UnityKanayamaCollision);
            float kSync = (cond == EvalCondition.UnityKanayamaAsync) ? 0.0f : 3.0f;

            if (!isTheoretical)
            {
                yield return StartCoroutine(ResetCubesForTrial(initGridX, initGridY, initTheta, ignoreCollision));
            }

            // Metric accumulators (evaluated over steps [TransientSteps .. TotalSteps - 1])
            double[] idlenessNorm = new double[NumCells];
            double[] cellSumNorm = new double[NumCells];
            bool[] cellVisited = new bool[NumCells];
            double sumINorm = 0.0;
            double sumISqNorm = 0.0;
            double tauMaxNorm = 0.0;

            double sumSqErrCell = 0.0;
            double maxErrCell = 0.0;
            long satCount = 0;
            long oobCount = 0;
            long offMatCount = 0;
            long overlapSteps = 0;
            double minDistMm = double.MaxValue;
            int contactsBeforeEval = 0;

            float[] refGx = new float[NumRobots];
            float[] refGy = new float[NumRobots];
            float[] refVx = new float[NumRobots];
            float[] refVy = new float[NumRobots];
            float[] nextVx = new float[NumRobots];
            float[] nextVy = new float[NumRobots];
            float[] robGx = new float[NumRobots];
            float[] robGy = new float[NumRobots];
            int[] cellOccupancy = new int[NumCells];

            if (!isTheoretical)
            {
                for (int r = 0; r < NumRobots; r++)
                {
                    contactTrackers[r].countingEnabled = true;
                }
            }

            for (int step = 0; step < TotalSteps; step++)
            {
                if (!isTheoretical)
                {
                    yield return new WaitForFixedUpdate();
                }

                // 1. Advance 4-stage hierarchical Chua dynamics by 1 RK4 step (dt_norm = 0.008)
                StepCoupledChuaRK4(kSync);
                ComputeCoupledDerivatives(chuaState, nextDeriv, kSync);

                // 2. Compute target position, velocity, acceleration and apply Kanayama / OpenLoop control
                for (int r = 0; r < NumRobots; r++)
                {
                    // Current step's target position & velocity from updated chuaState and nextDeriv
                    ComputeGridPosAndVel(chuaState, nextDeriv, r, out refGx[r], out refGy[r], out nextVx[r], out nextVy[r]);
                    // Previous step's velocity from k1 for exact physical acceleration
                    ComputeGridPosAndVel(chuaState, k1, r, out _, out _, out refVx[r], out refVy[r]);

                    float X_ref = CellSizeUnits * (refGx[r] - 2.0f);
                    float Y_ref = CellSizeUnits * (refGy[r] - 2.0f);
                    float dX_ref = nextVx[r];
                    float dY_ref = nextVy[r];
                    float ddX_ref = (nextVx[r] - refVx[r]) / FixedDtPhys;
                    float ddY_ref = (nextVy[r] - refVy[r]) / FixedDtPhys;

                    if (isTheoretical)
                    {
                        robGx[r] = refGx[r];
                        robGy[r] = refGy[r];
                        if (seed == 100 && seed100Log != null)
                        {
                            seed100Log[step].refGx[r] = refGx[r];
                            seed100Log[step].refGy[r] = refGy[r];
                        }
                        continue;
                    }

                    // Read robot pose from toio ID sensor (controller input)
                    Cube cube = cubes[r];
                    float X_rob_sensor = (cube.x - 250f) / UnifiedMatScale;
                    float Y_rob_sensor = -(cube.y - 250f) / UnifiedMatScale;
                    float theta = WrapToPi(-cube.angle * Mathf.Deg2Rad);

                    // True physical grid coordinate (matches sensor on-mat, remains accurate if OpenLoop leaves mat)
                    Vector3 wp = simCubes[r].transform.position;
                    float physGx = 2.0f + (wp.x * DotPerM / UnifiedMatScale) / CellSizeUnits;
                    float physGy = 2.0f + (wp.z * DotPerM / UnifiedMatScale) / CellSizeUnits;

                    bool onMat = cube.isGrounded && cube.x >= 45 && cube.x <= 455 && cube.y >= 45 && cube.y <= 455;
                    robGx[r] = onMat ? (2.0f + X_rob_sensor / CellSizeUnits) : physGx;
                    robGy[r] = onMat ? (2.0f + Y_rob_sensor / CellSizeUnits) : physGy;

                    // Kanayama tracking controller
                    float e_x = Mathf.Cos(theta) * (X_ref - X_rob_sensor) + Mathf.Sin(theta) * (Y_ref - Y_rob_sensor);
                    float e_y = -Mathf.Sin(theta) * (X_ref - X_rob_sensor) + Mathf.Cos(theta) * (Y_ref - Y_rob_sensor);

                    float v2 = dX_ref * dX_ref + dY_ref * dY_ref;
                    float v_ref = Mathf.Sqrt(v2);
                    float theta_ref = (v_ref > 1e-3f) ? Mathf.Atan2(dY_ref, dX_ref) : theta;
                    float e_theta = WrapToPi(theta_ref - theta);

                    float omega_ref = (dX_ref * ddY_ref - dY_ref * ddX_ref) / Mathf.Max(v2, 1e-4f);
                    omega_ref = Mathf.Clamp(omega_ref, -6.0f, 6.0f);

                    float v_cmd, omega_cmd;
                    if (isOpenLoop)
                    {
                        v_cmd = v_ref;
                        omega_cmd = omega_ref;
                    }
                    else
                    {
                        v_cmd = v_ref * Mathf.Cos(e_theta) + gainKx * e_x;
                        omega_cmd = omega_ref + gainKy * v_ref * e_y + gainKtheta * Mathf.Sin(e_theta);
                    }

                    float v_dots = v_cmd * UnifiedMatScale;
                    float uFwd = v_dots / VDotOverU;
                    float uRot = -omega_cmd * TireWidthDot / (2f * VDotOverU);

                    int uL = Mathf.Clamp(Mathf.RoundToInt(uFwd + uRot), -115, 115);
                    int uR = Mathf.Clamp(Mathf.RoundToInt(uFwd - uRot), -115, 115);

                    // Send motor order via CubeOrderBalancer without flooding debug log
                    if (CubeOrderBalancer.Instance.IsOrderable(cube))
                    {
                        cube.Move(uL, uR, 100);
                    }

                    // Record visual trails if requested (for OpenLoop start at step 0 to show drift-out clearly)
                    bool recNow = (cond == EvalCondition.UnityOpenLoop) ? (step % 2 == 0) : (step >= TransientSteps && (step % 2 == 0));
                    if (recNow && recordRefTrails != null && recordRobTrails != null)
                    {
                        if (step >= TransientSteps)
                            recordRefTrails[r].Add(GridToWorld(refGx[r], refGy[r], 0.004f));
                        recordRobTrails[r].Add(new Vector3(wp.x, 0.006f + r * 0.0005f, wp.z));
                    }

                    // Record seed 100 time series
                    if (seed == 100 && seed100Log != null)
                    {
                        float errMm = Mathf.Sqrt((robGx[r] - refGx[r]) * (robGx[r] - refGx[r]) +
                                                 (robGy[r] - refGy[r]) * (robGy[r] - refGy[r])) * MmPerCell;
                        if (cond == EvalCondition.UnityKanayamaSync)
                        {
                            seed100Log[step].kanGx[r] = robGx[r];
                            seed100Log[step].kanGy[r] = robGy[r];
                            seed100Log[step].kanErrMm[r] = errMm;
                            seed100Log[step].kanUL[r] = uL;
                            seed100Log[step].kanUR[r] = uR;
                        }
                        else if (cond == EvalCondition.UnityOpenLoop)
                        {
                            seed100Log[step].olGx[r] = robGx[r];
                            seed100Log[step].olGy[r] = robGy[r];
                            seed100Log[step].olErrMm[r] = errMm;
                            seed100Log[step].olUL[r] = uL;
                            seed100Log[step].olUR[r] = uR;
                        }
                        else if (cond == EvalCondition.UnityKanayamaCollision)
                        {
                            seed100Log[step].colGx[r] = robGx[r];
                            seed100Log[step].colGy[r] = robGy[r];
                            seed100Log[step].colErrMm[r] = errMm;
                        }
                    }

                    // Accumulate evaluation-window tracking & motor metrics
                    if (step >= TransientSteps)
                    {
                        double exCell = robGx[r] - refGx[r];
                        double eyCell = robGy[r] - refGy[r];
                        double errSq = exCell * exCell + eyCell * eyCell;
                        sumSqErrCell += errSq;
                        double errCell = Math.Sqrt(errSq);
                        if (errCell > maxErrCell) maxErrCell = errCell;

                        if (Mathf.Abs(uL) >= 115 || Mathf.Abs(uR) >= 115) satCount++;
                        if (physGx < 0.0f || physGx > 4.0f || physGy < 0.0f || physGy > 4.0f) oobCount++;
                        if (!onMat) offMatCount++;
                    }
                }

                // Capture contact count right at end of transient
                if (step == TransientSteps - 1 && !isTheoretical)
                {
                    contactsBeforeEval = 0;
                    for (int r = 0; r < NumRobots; r++) contactsBeforeEval += contactTrackers[r].contactCount;
                }

                // 3. Evaluation-window idleness, overlap, coverage, inter-robot distance
                if (step >= TransientSteps)
                {
                    Array.Clear(cellOccupancy, 0, NumCells);
                    for (int r = 0; r < NumRobots; r++)
                    {
                        int cellIdx = GridToCell1Based(robGx[r], robGy[r]) - 1; // 0..15
                        cellOccupancy[cellIdx]++;
                    }

                    bool hasOverlap = false;
                    for (int c = 0; c < NumCells; c++)
                    {
                        if (cellOccupancy[c] > 0)
                        {
                            idlenessNorm[c] = 0.0;
                            cellVisited[c] = true;
                            if (cellOccupancy[c] >= 2) hasOverlap = true;
                        }
                        else
                        {
                            idlenessNorm[c] += FixedDtNorm;
                        }

                        double val = idlenessNorm[c];
                        cellSumNorm[c] += val;
                        sumINorm += val;
                        sumISqNorm += val * val;
                        if (val > tauMaxNorm) tauMaxNorm = val;
                    }
                    if (hasOverlap) overlapSteps++;

                    // Pairwise inter-robot physical distance [mm]
                    for (int i = 0; i < NumRobots; i++)
                    {
                        for (int j = i + 1; j < NumRobots; j++)
                        {
                            double distMm;
                            if (isTheoretical)
                            {
                                double dxg = robGx[i] - robGx[j];
                                double dyg = robGy[i] - robGy[j];
                                distMm = Math.Sqrt(dxg * dxg + dyg * dyg) * MmPerCell;
                            }
                            else
                            {
                                Vector3 pi = simCubes[i].transform.position;
                                Vector3 pj = simCubes[j].transform.position;
                                double dxm = pi.x - pj.x;
                                double dzm = pi.z - pj.z;
                                distMm = Math.Sqrt(dxm * dxm + dzm * dzm) * 1000.0;
                            }
                            if (distMm < minDistMm) minDistMm = distMm;
                        }
                    }
                }
            }

            // Finalize contact counts
            int contactsTotal = 0;
            if (!isTheoretical)
            {
                for (int r = 0; r < NumRobots; r++)
                {
                    contactTrackers[r].countingEnabled = false;
                    contactsTotal += contactTrackers[r].contactCount;
                }
            }
            int contactsEval = Math.Max(0, contactsTotal - contactsBeforeEval);

            // Aggregate trial metrics
            double totalSamples = (double)EvalSteps * NumCells;
            double muINorm = sumINorm / totalSamples;
            double varINorm = Math.Max(0.0, (sumISqNorm / totalSamples) - (muINorm * muINorm));

            double[] cellMeanNorm = new double[NumCells];
            double cellVarSum = 0.0;
            int visitedCount = 0;
            for (int c = 0; c < NumCells; c++)
            {
                cellMeanNorm[c] = cellSumNorm[c] / EvalSteps;
                double diff = cellMeanNorm[c] - muINorm;
                cellVarSum += diff * diff;
                if (cellVisited[c]) visitedCount++;
            }
            double varCellNorm = cellVarSum / NumCells;

            double scaleTime = FixedDtPhys / FixedDtNorm; // 2.5
            double scaleTimeSq = scaleTime * scaleTime;   // 6.25

            double rmseCell = isTheoretical ? 0.0 : Math.Sqrt(sumSqErrCell / ((double)EvalSteps * NumRobots));
            double rmseMm = rmseCell * MmPerCell;
            double maxErrMm = maxErrCell * MmPerCell;
            double totalRobotSteps = (double)EvalSteps * NumRobots;

            var res = new TrialResult
            {
                condition = cond,
                seed = seed,
                rmseCell = rmseCell,
                rmseMm = rmseMm,
                maxErrMm = maxErrMm,
                motorSatPct = isTheoretical ? 0.0 : (100.0 * satCount / totalRobotSteps),
                muINorm = muINorm,
                muIPhys = muINorm * scaleTime,
                varINorm = varINorm,
                varIPhys = varINorm * scaleTimeSq,
                varCellNorm = varCellNorm,
                varCellPhys = varCellNorm * scaleTimeSq,
                tauMaxNorm = tauMaxNorm,
                tauMaxPhys = tauMaxNorm * scaleTime,
                overlapPct = 100.0 * overlapSteps / EvalSteps,
                coveragePct = 100.0 * visitedCount / NumCells,
                oobPct = isTheoretical ? 0.0 : (100.0 * oobCount / totalRobotSteps),
                offMatPct = isTheoretical ? 0.0 : (100.0 * offMatCount / totalRobotSteps),
                physContactsEval = contactsEval,
                physContactsTotal = contactsTotal,
                minDistMm = minDistMm,
                cellMeanNorm = cellMeanNorm
            };

            onComplete?.Invoke(res);
        }

        // ======== Full Batch Experiment Coroutine ========
        private IEnumerator RunBatchEvaluationCoroutine()
        {
            string outPath = Path.IsPathRooted(outputDir)
                ? outputDir
                : Path.Combine(Directory.GetCurrentDirectory(), outputDir);
            Directory.CreateDirectory(outPath);

            if (startSeed <= 100 && endSeed >= 100)
            {
                seed100Log = new Seed100StepData[TotalSteps];
                for (int s = 0; s < TotalSteps; s++) seed100Log[s] = new Seed100StepData();
            }

            var allResults = new List<TrialResult>();
            EvalCondition[] conditions =
            {
                EvalCondition.TheoreticalRef,
                EvalCondition.UnityKanayamaSync,
                EvalCondition.UnityKanayamaAsync,
                EvalCondition.UnityOpenLoop,
                EvalCondition.UnityKanayamaCollision
            };

            var swTotal = System.Diagnostics.Stopwatch.StartNew();

            foreach (var cond in conditions)
            {
                var swCond = System.Diagnostics.Stopwatch.StartNew();
                for (int seed = startSeed; seed <= endSeed; seed++)
                {
                    TrialResult tr = default;
                    yield return StartCoroutine(RunSingleTrial(cond, seed, r => tr = r));
                    allResults.Add(tr);

                    if ((seed - startSeed) % 10 == 0 || seed == endSeed)
                    {
                        Debug.Log($"[ChuaEval] {cond} seed={seed}: RMSE={tr.rmseMm:F2}mm, muI_norm={tr.muINorm:F3}s, tauMax_norm={tr.tauMaxNorm:F2}s, Olap={tr.overlapPct:F2}%, Cov={tr.coveragePct:F1}%, Contacts={tr.physContactsEval}, MinDist={tr.minDistMm:F1}mm");
                    }
                }
                Debug.Log($"[ChuaEval] Completed condition {cond} ({endSeed - startSeed + 1} seeds) in {swCond.Elapsed.TotalSeconds:F1}s");
            }

            // Write raw_trials.csv
            string rawCsvPath = Path.Combine(outPath, "raw_trials.csv");
            WriteRawTrialsCsv(rawCsvPath, allResults);

            // Write unity_seed100_timeseries.csv
            if (seed100Log != null)
            {
                string tsCsvPath = Path.Combine(outPath, "unity_seed100_timeseries.csv");
                WriteSeed100TimeseriesCsv(tsCsvPath, seed100Log);
            }

            Debug.Log($"[ChuaEval] ALL DONE in {swTotal.Elapsed.TotalSeconds:F1}s! Results saved to: {outPath}");
            Application.Quit(0);
        }

        private void WriteRawTrialsCsv(string path, List<TrialResult> results)
        {
            var sb = new StringBuilder();
            sb.Append("condition,seed,rmse_cell,rmse_mm,max_err_mm,motor_sat_pct,");
            sb.Append("mu_I_norm,mu_I_phys,var_I_norm,var_I_phys,var_cell_norm,var_cell_phys,");
            sb.Append("tau_max_norm,tau_max_phys,overlap_pct,coverage_pct,oob_pct,offmat_pct,");
            sb.Append("phys_contacts_eval,phys_contacts_total,min_dist_mm");
            for (int c = 1; c <= NumCells; c++) sb.Append($",cell_mean_norm_{c}");
            sb.AppendLine();

            var inv = CultureInfo.InvariantCulture;
            foreach (var r in results)
            {
                sb.AppendFormat(inv, "{0},{1},{2:F6},{3:F4},{4:F4},{5:F4},",
                    r.condition, r.seed, r.rmseCell, r.rmseMm, r.maxErrMm, r.motorSatPct);
                sb.AppendFormat(inv, "{0:F6},{1:F6},{2:F6},{3:F6},{4:F6},{5:F6},",
                    r.muINorm, r.muIPhys, r.varINorm, r.varIPhys, r.varCellNorm, r.varCellPhys);
                sb.AppendFormat(inv, "{0:F6},{1:F6},{2:F4},{3:F4},{4:F4},{5:F4},",
                    r.tauMaxNorm, r.tauMaxPhys, r.overlapPct, r.coveragePct, r.oobPct, r.offMatPct);
                sb.AppendFormat(inv, "{0},{1},{2:F4}",
                    r.physContactsEval, r.physContactsTotal, r.minDistMm);
                for (int c = 0; c < NumCells; c++)
                    sb.AppendFormat(inv, ",{0:F6}", r.cellMeanNorm[c]);
                sb.AppendLine();
            }
            File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
        }

        private void WriteSeed100TimeseriesCsv(string path, Seed100StepData[] log)
        {
            var sb = new StringBuilder();
            sb.Append("step,t_phys,t_norm");
            for (int r = 0; r < NumRobots; r++)
            {
                sb.Append($",ref_gx_{r},ref_gy_{r},kan_gx_{r},kan_gy_{r},kan_err_mm_{r},kan_uL_{r},kan_uR_{r}");
                sb.Append($",ol_gx_{r},ol_gy_{r},ol_err_mm_{r},ol_uL_{r},ol_uR_{r},col_gx_{r},col_gy_{r},col_err_mm_{r}");
            }
            sb.AppendLine();

            var inv = CultureInfo.InvariantCulture;
            for (int s = 0; s < log.Length; s++)
            {
                var d = log[s];
                sb.AppendFormat(inv, "{0},{1:F4},{2:F4}", s, (s + 1) * FixedDtPhys, (s + 1) * FixedDtNorm);
                for (int r = 0; r < NumRobots; r++)
                {
                    sb.AppendFormat(inv, ",{0:F5},{1:F5},{2:F5},{3:F5},{4:F3},{5},{6}",
                        d.refGx[r], d.refGy[r], d.kanGx[r], d.kanGy[r], d.kanErrMm[r], d.kanUL[r], d.kanUR[r]);
                    sb.AppendFormat(inv, ",{0:F5},{1:F5},{2:F3},{3},{4},{5:F5},{6:F5},{7:F3}",
                        d.olGx[r], d.olGy[r], d.olErrMm[r], d.olUL[r], d.olUR[r], d.colGx[r], d.colGy[r], d.colErrMm[r]);
                }
                sb.AppendLine();
            }
            File.WriteAllText(path, sb.ToString(), new UTF8Encoding(false));
        }

        // ======== High-Resolution Top-Down Screenshot Capture ========
        private IEnumerator RunScreenshotCaptureCoroutine()
        {
            string outPath = Path.IsPathRooted(outputDir)
                ? outputDir
                : Path.Combine(Directory.GetCurrentDirectory(), outputDir);
            Directory.CreateDirectory(outPath);

            // Disable Stage's default bright spot lights to avoid washing out the white cubes & mat
            foreach (var l in FindObjectsByType<Light>(FindObjectsSortMode.None))
            {
                l.enabled = false;
            }

            // Add clean angled overhead directional light with crisp shadows so 3D toio cubes pop clearly
            var lightObj = new GameObject("TopDownDirLight");
            var light = lightObj.AddComponent<Light>();
            light.type = LightType.Directional;
            light.intensity = 1.05f;
            light.color = new Color(1.0f, 0.99f, 0.97f);
            light.shadows = LightShadows.Soft;
            light.shadowStrength = 0.72f;
            light.shadowBias = 0.002f;
            light.shadowNormalBias = 0.01f;
            lightObj.AddComponent<UniversalAdditionalLightData>();
            lightObj.transform.rotation = Quaternion.Euler(58f, -32f, 0f);

            // Subtle ambient tint so white cubes have clear 3D side-face shading against the mat
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(0.55f, 0.57f, 0.62f);

            // High-angle slight oblique perspective camera showing 3D cube geometry, shadows, mat, and full 4x4 grid
            var camObj = new GameObject("TopDownScreenshotCam");
            var cam = camObj.AddComponent<Camera>();
            cam.orthographic = false;
            cam.fieldOfView = 36f;
            cam.transform.position = new Vector3(0f, 0.96f, -0.20f);
            cam.transform.LookAt(new Vector3(0f, 0.0f, -0.01f), Vector3.up);
            cam.nearClipPlane = 0.05f;
            cam.farClipPlane = 5.0f;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.16f, 0.18f, 0.22f, 1.0f);
            var urpCam = camObj.AddComponent<UniversalAdditionalCameraData>();
            urpCam.renderPostProcessing = false;
            urpCam.antialiasing = AntialiasingMode.SubpixelMorphologicalAntiAliasing;

            // 1. Capture Condition 2: Kanayama Sync
            yield return StartCoroutine(CaptureConditionScene(
                cam, EvalCondition.UnityKanayamaSync, screenshotSeed,
                Path.Combine(outPath, "unity_4robots_kanayama_scene.png")));

            // 2. Capture Condition 4: Open Loop
            yield return StartCoroutine(CaptureConditionScene(
                cam, EvalCondition.UnityOpenLoop, screenshotSeed,
                Path.Combine(outPath, "unity_4robots_openloop_scene.png")));

            Debug.Log("[ChuaEval] Screenshots captured successfully!");
            Application.Quit(0);
        }

        private Texture2D CreateDashTexture()
        {
            var tex = new Texture2D(16, 1, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Repeat;
            tex.filterMode = FilterMode.Point;
            for (int x = 0; x < 16; x++)
            {
                tex.SetPixel(x, 0, (x < 9) ? Color.white : new Color(1f, 1f, 1f, 0f));
            }
            tex.Apply();
            return tex;
        }

        private IEnumerator CaptureConditionScene(Camera cam, EvalCondition cond, int seed, string pngPath)
        {
            ClearVisualObjects();

            var refTrails = new List<Vector3>[NumRobots];
            var robTrails = new List<Vector3>[NumRobots];
            for (int r = 0; r < NumRobots; r++)
            {
                refTrails[r] = new List<Vector3>();
                robTrails[r] = new List<Vector3>();
            }

            TrialResult tr = default;
            yield return StartCoroutine(RunSingleTrial(cond, seed, res => tr = res, refTrails, robTrails));
            Debug.Log($"[ChuaEval-Screenshot] {cond} seed={seed}: RMSE={tr.rmseMm:F2}mm, muI_norm={tr.muINorm:F3}s, Olap={tr.overlapPct:F2}%");

            // Freeze cubes at final poses and set distinct LED colors
            for (int r = 0; r < NumRobots; r++)
            {
                simCubes[r].forceStop = true;
                simBodies[r].linearVelocity = Vector3.zero;
                simBodies[r].angularVelocity = Vector3.zero;
                Color c = RobotColors[r];
                var ledTr = simCubes[r].transform.Find("LED");
                if (ledTr != null)
                {
                    var rend = ledTr.GetComponent<Renderer>();
                    if (rend != null) rend.material.color = c;
                }
            }

            // Draw 4x4 Grid Lines ([0,4] x [0,4] in grid coords -> [70,430] dots)
            Shader lineShader = Shader.Find("Sprites/Default");
            DrawGridLines(lineShader);

            // Draw theoretical reference trajectories (thin dashed semi-transparent)
            Texture2D dashTex = CreateDashTexture();
            for (int r = 0; r < NumRobots; r++)
            {
                Color cRef = Color.Lerp(RobotColors[r], Color.black, 0.35f);
                cRef.a = 0.45f;
                DrawDashedTrail($"RefTrail_{r}", refTrails[r], cRef, 0.0018f, lineShader, dashTex);
            }

            // Draw actual robot trajectories (thick, vivid solid lines)
            for (int r = 0; r < NumRobots; r++)
            {
                Color cRob = RobotColors[r];
                cRob.a = 0.92f;
                DrawLineStrip($"RobTrail_{r}", robTrails[r], cRob, 0.0036f, lineShader);

                // Colored ring marker around each robot's final position for clear identification
                Vector3 wp = simCubes[r].transform.position;
                DrawRobotRing($"RobotRing_{r}", new Vector3(wp.x, 0.025f, wp.z), 0.024f, RobotColors[r], 0.0040f, lineShader);
            }

            // Wait 2 frames for Unity to finish updating LineRenderers
            yield return null;
            yield return new WaitForEndOfFrame();

            // Render to high-res 1600x1600 RenderTexture and save PNG
            int resW = 1600, resH = 1600;
            RenderTexture rt = new RenderTexture(resW, resH, 24, RenderTextureFormat.ARGB32);
            rt.antiAliasing = 4;
            cam.targetTexture = rt;
            cam.Render();

            RenderTexture prev = RenderTexture.active;
            RenderTexture.active = rt;
            Texture2D tex = new Texture2D(resW, resH, TextureFormat.RGB24, false);
            tex.ReadPixels(new Rect(0, 0, resW, resH), 0, 0);
            tex.Apply();

            cam.targetTexture = null;
            RenderTexture.active = prev;
            Destroy(rt);
            Destroy(dashTex);

            byte[] pngBytes = tex.EncodeToPNG();
            File.WriteAllBytes(pngPath, pngBytes);
            Destroy(tex);
            Debug.Log($"[ChuaEval-Screenshot] Saved {pngPath} ({pngBytes.Length / 1024} KB)");
        }

        private void ClearVisualObjects()
        {
            foreach (var obj in visualObjects)
            {
                if (obj != null) Destroy(obj);
            }
            visualObjects.Clear();
        }

        private void DrawGridLines(Shader shader)
        {
            Color gridCol = new Color(0.12f, 0.14f, 0.18f, 0.85f);
            Color outerCol = new Color(0.05f, 0.08f, 0.12f, 1.0f);
            for (int k = 0; k <= 4; k++)
            {
                bool isBorder = (k == 0 || k == 4);
                float width = isBorder ? 0.0040f : 0.0022f;
                Color col = isBorder ? outerCol : gridCol;

                // Vertical line x = k
                DrawLineStrip($"GridV_{k}", new List<Vector3>
                {
                    GridToWorld(k, 0f, 0.003f),
                    GridToWorld(k, 4f, 0.003f)
                }, col, width, shader);

                // Horizontal line y = k
                DrawLineStrip($"GridH_{k}", new List<Vector3>
                {
                    GridToWorld(0f, k, 0.003f),
                    GridToWorld(4f, k, 0.003f)
                }, col, width, shader);
            }
        }

        private void DrawLineStrip(string name, List<Vector3> pts, Color color, float width, Shader shader)
        {
            if (pts == null || pts.Count < 2) return;
            var obj = new GameObject(name);
            obj.transform.rotation = Quaternion.Euler(90f, 0f, 0f);
            var lr = obj.AddComponent<LineRenderer>();
            lr.useWorldSpace = true;
            lr.alignment = LineAlignment.TransformZ;
            lr.positionCount = pts.Count;
            lr.SetPositions(pts.ToArray());
            lr.startWidth = width;
            lr.endWidth = width;
            lr.numCapVertices = 2;
            lr.numCornerVertices = 2;
            lr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            lr.receiveShadows = false;
            var mat = new Material(shader);
            mat.color = color;
            lr.material = mat;
            lr.startColor = color;
            lr.endColor = color;
            visualObjects.Add(obj);
        }

        private void DrawDashedTrail(string name, List<Vector3> pts, Color color, float width, Shader shader, Texture2D dashTex)
        {
            if (pts == null || pts.Count < 2) return;
            var obj = new GameObject(name);
            obj.transform.rotation = Quaternion.Euler(90f, 0f, 0f);
            var lr = obj.AddComponent<LineRenderer>();
            lr.useWorldSpace = true;
            lr.alignment = LineAlignment.TransformZ;
            lr.positionCount = pts.Count;
            lr.SetPositions(pts.ToArray());
            lr.startWidth = width;
            lr.endWidth = width;
            lr.textureMode = LineTextureMode.Tile;
            lr.textureScale = new Vector2(80f, 1f);
            lr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            lr.receiveShadows = false;
            var mat = new Material(shader);
            mat.mainTexture = dashTex;
            mat.color = color;
            lr.material = mat;
            lr.startColor = color;
            lr.endColor = color;
            visualObjects.Add(obj);
        }

        private void DrawRobotRing(string name, Vector3 center, float radius, Color color, float width, Shader shader)
        {
            int segs = 32;
            var pts = new List<Vector3>(segs + 1);
            for (int i = 0; i <= segs; i++)
            {
                float ang = (2f * Mathf.PI * i) / segs;
                pts.Add(new Vector3(center.x + radius * Mathf.Cos(ang), center.y, center.z + radius * Mathf.Sin(ang)));
            }
            DrawLineStrip(name, pts, color, width, shader);
        }
    }
}
