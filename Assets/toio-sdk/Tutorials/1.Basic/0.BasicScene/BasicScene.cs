using UnityEngine;
using toio;
using toio.Simulator;
using System.Collections.Generic;

namespace toio.tutorial
{
    public class BasicScene : MonoBehaviour
    {
        public enum ChaosType { Thomas, Rossler, Lorenz, Halvorsen }

        [Header("=== カオス力学系の選択 ===")]
        public ChaosType chaosType = ChaosType.Thomas;
        public float couplingK = 0.6f;       // 同期結合係数 K

        [Header("=== 時間の進行速度 (倍速設定) ===")]
        [Range(0.2f, 10.0f)]
        public float timeScale = 1.0f;       // シミュレーション全体の時間進行倍率 (Time.timeScale)
        public float userSpeedScale = 1.0f;  // カオス軌道自体の移動速度倍率

        [Header("=== Kanayama追従ゲイン (統一座標系) ===")]
        public float gainKx = 1.2f;
        public float gainKy = 0.25f;
        public float gainKtheta = 1.5f;

        private CubeManager cubeManager;
        private bool isConnected = false;
        private bool isInitialized = false;
        private ChaosType lastChaosType;
        private float simTime = 0f;

        // 2台分のカオス内部状態変数 (x, y, z)
        private float[] x = new float[2];
        private float[] y = new float[2];
        private float[] z = new float[2];

        // 軌跡描画用リスト
        private List<Vector3> idealPoints1 = new List<Vector3>();
        private List<Vector3> idealPoints2 = new List<Vector3>();
        private List<Vector3> robotPoints1 = new List<Vector3>();
        private List<Vector3> robotPoints2 = new List<Vector3>();
        private const int MaxTrailPoints = 5000;

        private Material idealMat1, idealMat2;
        private Material robotMat1, robotMat2;

        // toio SDK公式物理定数 (Mat.cs / CubeSimulator.cs 準拠)
        private const float DotPerM = 411f / 0.560f;                                // 約 733.93 dots/m
        private const float VDotOverU = 4.3f * Mathf.PI * 0.0125f / 60f * DotPerM;  // 約 2.066 (dots/s)/u
        private const float TireWidthDot = 0.0266f * DotPerM;                       // 約 19.52 dots
        private const float UnifiedMatScale = 15.0f;                                // 中間発表と同一の基準スケール (15 dots/unit)

        // 各カオス系を中間発表と同一の正規化空間 X,Y ∈ [-8, 8]・同一速度帯へ写像する係数
        private void GetNormalizationParams(out float stateToUnifiedScale, out float baseTimeScale, out float defaultK)
        {
            switch (chaosType)
            {
                case ChaosType.Thomas:
                    stateToUnifiedScale = 2.0f;   // x ∈ [-4, 4] -> X ∈ [-8, 8]
                    baseTimeScale = 1.0f;
                    defaultK = 0.6f;
                    break;
                case ChaosType.Rossler:
                    stateToUnifiedScale = 0.60f;  // x ∈ [-15, 15] -> X ∈ [-9, 9]
                    baseTimeScale = 0.50f;        // 中間発表と同一のsimSpeed=0.5
                    defaultK = 0.6f;
                    break;
                case ChaosType.Lorenz:
                    stateToUnifiedScale = 0.38f;  // x ∈ [-20, 20] -> X ∈ [-7.6, 7.6]
                    baseTimeScale = 0.04f;        // Lorenz固有の高速な時間発展を実機速度へ正規化
                    defaultK = 4.0f;
                    break;
                case ChaosType.Halvorsen:
                    stateToUnifiedScale = 0.70f;  // x ∈ [-11, 11] -> X ∈ [-7.7, 7.7]
                    baseTimeScale = 0.08f;        // Halvorsen固有の時間発展を実機速度へ正規化
                    defaultK = 1.0f;
                    break;
                default:
                    stateToUnifiedScale = 1.0f;
                    baseTimeScale = 0.5f;
                    defaultK = 0.6f;
                    break;
            }
        }

        async void Start()
        {
            Time.timeScale = 1.0f;
            idealMat1 = MakeMaterial(new Color(0.1f, 1.0f, 0.2f, 0.9f)); // 緑: ロボット1 目標軌道
            idealMat2 = MakeMaterial(new Color(1.0f, 0.9f, 0.0f, 0.9f)); // 黄: ロボット2 目標軌道
            robotMat1 = MakeMaterial(new Color(0.0f, 0.8f, 1.0f, 0.9f)); // 水色: ロボット1 実軌跡
            robotMat2 = MakeMaterial(new Color(1.0f, 0.1f, 0.7f, 0.9f)); // 赤紫: ロボット2 実軌跡

            // シミュレータ上にキューブが1台しかない場合は複製して2台配置
            var simCubes = GameObject.FindObjectsOfType<CubeSimulator>();
            if (simCubes != null && simCubes.Length == 1)
            {
                simCubes[0].gameObject.transform.position = new Vector3(0.08f, 0f, 0.06f);
                GameObject secondObj = Instantiate(simCubes[0].gameObject);
                secondObj.name = "cube_2";
                secondObj.transform.position = new Vector3(-0.08f, 0f, -0.06f);
            }

            await System.Threading.Tasks.Task.Delay(300);

            // 完全同期して同一軌道を走る際、物理コライダー同士が衝突して弾き飛ばされるのを防ぐ
            var allSimCubes = GameObject.FindObjectsOfType<CubeSimulator>();
            if (allSimCubes.Length >= 2)
            {
                var cols0 = allSimCubes[0].GetComponentsInChildren<Collider>();
                var cols1 = allSimCubes[1].GetComponentsInChildren<Collider>();
                foreach (var c0 in cols0)
                    foreach (var c1 in cols1)
                        Physics.IgnoreCollision(c0, c1, true);
            }

            cubeManager = new CubeManager();
            await cubeManager.MultiConnect(2);
            if (cubeManager.cubes.Count >= 2)
            {
                isConnected = true;
            }
        }

        // ロボットの実際の初期位置に合わせてカオス状態変数 (x, y) を初期化
        private void InitializeFromRobotPositions()
        {
            float S, T_s, defaultK;
            GetNormalizationParams(out S, out T_s, out defaultK);
            couplingK = defaultK;
            lastChaosType = chaosType;
            simTime = 0f;

            idealPoints1.Clear();
            idealPoints2.Clear();
            robotPoints1.Clear();
            robotPoints2.Clear();

            for (int i = 0; i < 2; i++)
            {
                Cube c = cubeManager.cubes[i];
                // 統一座標系 (X_rob, Y_rob) を算出し、各アトラクタの内部座標 x = X_rob / S へ逆変換して初期値を完全一致させる
                float X_rob = (c.x - 250f) / UnifiedMatScale;
                float Y_rob = -(c.y - 250f) / UnifiedMatScale;
                x[i] = X_rob / S;
                y[i] = Y_rob / S;

                switch (chaosType)
                {
                    case ChaosType.Thomas:
                        z[i] = (i == 0) ? 0.5f : -0.5f;
                        break;
                    case ChaosType.Rossler:
                        z[i] = 1.0f;
                        break;
                    case ChaosType.Lorenz:
                        z[i] = (i == 0) ? 20.0f : 25.0f;
                        break;
                    case ChaosType.Halvorsen:
                        z[i] = (i == 0) ? 0.0f : 1.0f;
                        break;
                }
            }

            isInitialized = true;
        }

        // 各カオスダイナミクスと同期結合項 K(s_j - s_i)
        private void GetDerivatives(float[] px, float[] py, float[] pz, float[] dx, float[] dy, float[] dz, float kEff)
        {
            for (int i = 0; i < 2; i++)
            {
                int j = 1 - i;
                // 双方向拡散結合項 (Synchronization coupling term)
                float syncX = kEff * (px[j] - px[i]);
                float syncY = kEff * (py[j] - py[i]);
                float syncZ = kEff * (pz[j] - pz[i]);

                switch (chaosType)
                {
                    case ChaosType.Thomas:
                        float b_th = 0.19f;
                        dx[i] = -b_th * px[i] + Mathf.Sin(py[i]) + syncX;
                        dy[i] = -b_th * py[i] + Mathf.Sin(pz[i]) + syncY;
                        dz[i] = -b_th * pz[i] + Mathf.Sin(px[i]) + syncZ;
                        break;

                    case ChaosType.Rossler:
                        float a_r = 0.165f, b_r = 0.2f, c_r = 10.0f;
                        dx[i] = -py[i] - pz[i] + syncX;
                        dy[i] = px[i] + a_r * py[i] + syncY;
                        dz[i] = b_r + pz[i] * (px[i] - c_r) + syncZ;
                        break;

                    case ChaosType.Lorenz:
                        float sig = 10.0f, rho = 28.0f, bet = 8.0f / 3.0f;
                        dx[i] = sig * (py[i] - px[i]) + syncX;
                        dy[i] = px[i] * (rho - pz[i]) - py[i] + syncY;
                        dz[i] = px[i] * py[i] - bet * pz[i] + syncZ;
                        break;

                    case ChaosType.Halvorsen:
                        float a_h = 1.89f;
                        dx[i] = -a_h * px[i] - 4f * py[i] - 4f * pz[i] - py[i] * py[i] + syncX;
                        dy[i] = -a_h * py[i] - 4f * pz[i] - 4f * px[i] - pz[i] * pz[i] + syncY;
                        dz[i] = -a_h * pz[i] - 4f * px[i] - 4f * py[i] - px[i] * px[i] + syncZ;
                        break;
                }
            }
        }

        private float WrapToPi(float angle)
        {
            return Mathf.Repeat(angle + Mathf.PI, 2f * Mathf.PI) - Mathf.PI;
        }

        void Update()
        {
            // 接続完了後は、設定された倍速 (timeScale) を Unity の Time.timeScale に反映
            if (isInitialized)
            {
                Time.timeScale = Mathf.Clamp(timeScale, 0.2f, 10.0f);
            }
        }

        void FixedUpdate()
        {
            if (!isConnected || cubeManager.cubes.Count < 2) return;

            // 両方のキューブのセンサー座標が有効になるまで待機
            if (cubeManager.cubes[0].x <= 10 || cubeManager.cubes[1].x <= 10) return;

            // 初回フレーム、またはInspectorでChaosTypeが切り替えられた時にロボット初期位置から初期化
            if (!isInitialized || chaosType != lastChaosType)
            {
                InitializeFromRobotPositions();
            }

            // FixedUpdate 内で固定刻み幅 (0.02s) を用いることで、Time.timeScale を何倍に上げても
            // カオス積分・通信遅延・モーター物理・Kanayama制御周期のバランスが一切崩れず正確に倍速進行する
            float dt = Time.fixedDeltaTime;
            if (dt <= 0f) return;
            simTime += dt;

            float S, baseTimeScale, defaultK;
            GetNormalizationParams(out S, out baseTimeScale, out defaultK);
            float T_s = baseTimeScale * Mathf.Max(0.1f, userSpeedScale);
            float dtSim = dt * T_s;

            // 開始直後の急激な引張りによる速度飽和を防ぐため、結合係数Kを最初の3秒で滑らかに立ち上げる
            float kEff = couplingK * Mathf.Clamp01(simTime / 3.0f);

            // --- 1. RK4積分 ---
            float[] dx1 = new float[2], dy1 = new float[2], dz1 = new float[2];
            float[] dx2 = new float[2], dy2 = new float[2], dz2 = new float[2];
            float[] dx3 = new float[2], dy3 = new float[2], dz3 = new float[2];
            float[] dx4 = new float[2], dy4 = new float[2], dz4 = new float[2];
            float[] tx = new float[2], ty = new float[2], tz = new float[2];

            GetDerivatives(x, y, z, dx1, dy1, dz1, kEff);
            for (int i = 0; i < 2; i++) {
                tx[i] = x[i] + 0.5f * dtSim * dx1[i];
                ty[i] = y[i] + 0.5f * dtSim * dy1[i];
                tz[i] = z[i] + 0.5f * dtSim * dz1[i];
            }
            GetDerivatives(tx, ty, tz, dx2, dy2, dz2, kEff);
            for (int i = 0; i < 2; i++) {
                tx[i] = x[i] + 0.5f * dtSim * dx2[i];
                ty[i] = y[i] + 0.5f * dtSim * dy2[i];
                tz[i] = z[i] + 0.5f * dtSim * dz2[i];
            }
            GetDerivatives(tx, ty, tz, dx3, dy3, dz3, kEff);
            for (int i = 0; i < 2; i++) {
                tx[i] = x[i] + dtSim * dx3[i];
                ty[i] = y[i] + dtSim * dy3[i];
                tz[i] = z[i] + dtSim * dz3[i];
            }
            GetDerivatives(tx, ty, tz, dx4, dy4, dz4, kEff);

            for (int i = 0; i < 2; i++)
            {
                x[i] += (dtSim / 6f) * (dx1[i] + 2f * dx2[i] + 2f * dx3[i] + dx4[i]);
                y[i] += (dtSim / 6f) * (dy1[i] + 2f * dy2[i] + 2f * dy3[i] + dy4[i]);
                z[i] += (dtSim / 6f) * (dz1[i] + 2f * dz2[i] + 2f * dz3[i] + dz4[i]);
            }

            // --- 2. 統一物理座標系 (UnifiedMatScale = 15.0 dots/unit) における純粋なKanayama追従制御 ---
            for (int i = 0; i < 2; i++)
            {
                Cube cube = cubeManager.cubes[i];

                // 目標位置・目標速度・目標加速度を統一座標系（実時間 [1/s] 基準）へ変換
                float X_ref = x[i] * S;
                float Y_ref = y[i] * S;
                float dX_ref = dx1[i] * S * T_s;
                float dY_ref = dy1[i] * S * T_s;
                float ddX_ref = ((dx4[i] - dx1[i]) / (dtSim + 1e-6f)) * S * (T_s * T_s);
                float ddY_ref = ((dy4[i] - dy1[i]) / (dtSim + 1e-6f)) * S * (T_s * T_s);

                // ロボット実座標・姿勢角を同じ統一座標系へ変換
                float X_rob = (cube.x - 250f) / UnifiedMatScale;
                float Y_rob = -(cube.y - 250f) / UnifiedMatScale;
                float theta = -cube.angle * Mathf.Deg2Rad;

                // 3D空間への軌跡描画記録
                if (i == 0)
                {
                    AddTrailPoint(idealPoints1, ToWorld(X_ref, Y_ref, 0.015f));
                    AddTrailPoint(robotPoints1, ToWorld(X_rob, Y_rob, 0.012f));
                }
                else
                {
                    AddTrailPoint(idealPoints2, ToWorld(X_ref, Y_ref, 0.015f));
                    AddTrailPoint(robotPoints2, ToWorld(X_rob, Y_rob, 0.012f));
                }

                // --- 純粋な Kanayama 軌道追従制御則 (中間発表 Mode C と完全同一の数式) ---
                float e_x = Mathf.Cos(theta) * (X_ref - X_rob) + Mathf.Sin(theta) * (Y_ref - Y_rob);
                float e_y = -Mathf.Sin(theta) * (X_ref - X_rob) + Mathf.Cos(theta) * (Y_ref - Y_rob);

                float v_ref = Mathf.Sqrt(dX_ref * dX_ref + dY_ref * dY_ref);
                float theta_ref = Mathf.Atan2(dY_ref, dX_ref);
                float e_theta = WrapToPi(theta_ref - theta);

                float omega_ref = (dX_ref * ddY_ref - dY_ref * ddX_ref) / (v_ref * v_ref + 0.05f);
                omega_ref = Mathf.Clamp(omega_ref, -2.0f, 2.0f);

                float v_cmd = v_ref * Mathf.Cos(e_theta) + gainKx * e_x;
                float omega_cmd = omega_ref + gainKy * v_ref * e_y + gainKtheta * Mathf.Sin(e_theta);

                // モーター指令への変換 (dX_ref, dY_ref に既に T_s が含まれているため実時間 [dots/s] に直結)
                float v_dots = v_cmd * UnifiedMatScale;

                float uFwd = v_dots / VDotOverU;
                float uRot = -omega_cmd * TireWidthDot / (2f * VDotOverU);

                int uL = Mathf.Clamp(Mathf.RoundToInt(uFwd + uRot), -115, 115);
                int uR = Mathf.Clamp(Mathf.RoundToInt(uFwd - uRot), -115, 115);

                cube.Move(uL, uR, 100);
            }
        }

        private void AddTrailPoint(List<Vector3> list, Vector3 pt)
        {
            if (list.Count > 0 && (list[list.Count - 1] - pt).sqrMagnitude < 0.000001f) return;
            list.Add(pt);
            if (list.Count > MaxTrailPoints)
            {
                list.RemoveAt(0);
            }
        }

        private Vector3 ToWorld(float ux, float uy, float height)
        {
            return new Vector3(ux * UnifiedMatScale / DotPerM, height, uy * UnifiedMatScale / DotPerM);
        }

        void OnDestroy()
        {
            Time.timeScale = 1.0f;
        }

        void OnGUI()
        {
            GUI.Box(new Rect(10, 10, 360, 230), "<b>軌跡の凡例 & 時間速度設定</b>");

            GUIStyle style1 = new GUIStyle(GUI.skin.label) { normal = { textColor = Color.green }, fontSize = 14, fontStyle = FontStyle.Bold };
            GUIStyle style2 = new GUIStyle(GUI.skin.label) { normal = { textColor = Color.yellow }, fontSize = 14, fontStyle = FontStyle.Bold };
            GUIStyle style3 = new GUIStyle(GUI.skin.label) { normal = { textColor = Color.cyan }, fontSize = 14, fontStyle = FontStyle.Bold };
            GUIStyle style4 = new GUIStyle(GUI.skin.label) { normal = { textColor = new Color(1f, 0.3f, 0.9f) }, fontSize = 14, fontStyle = FontStyle.Bold };
            GUIStyle infoStyle = new GUIStyle(GUI.skin.label) { fontSize = 13, normal = { textColor = Color.white } };

            GUI.Label(new Rect(20, 35, 340, 22), "―― 緑線 (Green)   : ロボット1 目標カオス軌道", style1);
            GUI.Label(new Rect(20, 57, 340, 22), "―― 黄線 (Yellow)  : ロボット2 目標カオス軌道", style2);
            GUI.Label(new Rect(20, 79, 340, 22), "―― 水色 (Cyan)    : ロボット1 実際の走行軌跡", style3);
            GUI.Label(new Rect(20, 101, 340, 22), "―― 赤紫 (Magenta) : ロボット2 実際の走行軌跡", style4);

            float syncErr = Mathf.Sqrt((x[0] - x[1]) * (x[0] - x[1]) + (y[0] - y[1]) * (y[0] - y[1]));
            string status = isInitialized
                ? $"カオス: {chaosType} (K={couplingK:F1}) | 同期誤差: {syncErr:F3}"
                : "ロボット接続・初期位置取得中...";
            GUI.Label(new Rect(20, 128, 340, 22), status, infoStyle);

            // 時間の進行速度 (TimeScale) の画面上コントロール
            GUI.Label(new Rect(20, 155, 160, 22), $"時間の速さ: {timeScale:F1}x 倍速", infoStyle);
            timeScale = GUI.HorizontalSlider(new Rect(175, 160, 175, 20), timeScale, 0.5f, 10.0f);

            float[] presets = { 1f, 2f, 3f, 5f, 10f };
            for (int i = 0; i < presets.Length; i++)
            {
                if (GUI.Button(new Rect(20 + i * 66, 185, 60, 26), $"{presets[i]}x"))
                {
                    timeScale = presets[i];
                }
            }
        }

        void OnRenderObject()
        {
            if (idealMat1 == null) idealMat1 = MakeMaterial(new Color(0.1f, 1.0f, 0.2f, 0.9f));
            if (idealMat2 == null) idealMat2 = MakeMaterial(new Color(1.0f, 0.9f, 0.0f, 0.9f));
            if (robotMat1 == null) robotMat1 = MakeMaterial(new Color(0.0f, 0.8f, 1.0f, 0.9f));
            if (robotMat2 == null) robotMat2 = MakeMaterial(new Color(1.0f, 0.1f, 0.7f, 0.9f));

            DrawStrip(idealMat1, idealPoints1);
            DrawStrip(idealMat2, idealPoints2);
            DrawStrip(robotMat1, robotPoints1);
            DrawStrip(robotMat2, robotPoints2);
        }

        void DrawStrip(Material mat, List<Vector3> points)
        {
            if (points == null || points.Count < 2) return;
            mat.SetPass(0);
            GL.PushMatrix();
            GL.MultMatrix(Matrix4x4.identity);
            GL.Begin(GL.LINES);
            GL.Color(mat.color);
            for (int i = 0; i < points.Count - 1; i++)
            {
                GL.Vertex(points[i]);
                GL.Vertex(points[i + 1]);
            }
            GL.End();
            GL.PopMatrix();
        }

        Material MakeMaterial(Color color)
        {
            var s = Shader.Find("Hidden/Internal-Colored") ?? Shader.Find("Unlit/Color");
            var m = new Material(s) { hideFlags = HideFlags.HideAndDontSave };
            m.SetInt("_SrcBlend", (int)UnityEngine.Rendering.BlendMode.One);
            m.SetInt("_DstBlend", (int)UnityEngine.Rendering.BlendMode.Zero);
            m.SetInt("_Cull", (int)UnityEngine.Rendering.CullMode.Off);
            m.SetInt("_ZWrite", 0);
            m.SetInt("_ZTest", (int)UnityEngine.Rendering.CompareFunction.Always);
            m.color = color;
            return m;
        }
    }
}
