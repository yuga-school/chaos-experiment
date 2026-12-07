// Core Unity C# Implementation: 4-Stage Hierarchical 90-deg Rotated Chua
// Stage-Independent Synchronization (RK4) and Kanayama Tracking Controller
// Target platform: toio SDK for Unity (MatType.toio_collection_front)
using UnityEngine;
using toio;

public class HierarchicalChuaCore : MonoBehaviour
{
    // Physical constants of toio Core Cube (Mat.cs / CubeSimulator.cs)
    private const float DotPerM = 411f / 0.560f;
    private const float VDotOverU = 4.3f * Mathf.PI * 0.0125f / 60f * DotPerM;
    private const float TireWidthDot = 0.0266f * DotPerM;
    private const float UnifiedMatScale = 15.0f; // 15 dots = 1 simulator unit
    private const float CellUnits = 6.0f;        // 1 cell = 90 dots = 6 units

    // Chua circuit and 4-stage hierarchical patrol parameters
    private const float Alpha = 15.6f, Beta = 28.0f;
    private const float M0 = -1.143f, M1 = -0.714f;
    private const float ScaleGain = 0.80f, BaseTimeScale = 0.40f;
    private const float FixedDt = 0.02f; // 50 Hz; dt_chua = 0.02 * 0.40 = 0.008
    public float couplingK = 3.0f;
    public float gainKx = 0.5f, gainKy = 0.1f, gainKtheta = 0.5f;

    private static readonly int[] Axis = { 0, 1, 0, 1 };      // 0: X, 1: Y
    private static readonly int[] BitLvl = { 0, 0, 1, 1 };
    private static readonly float[] Scale = { 1f, 1f, 2f, 2f };
    private static readonly float[] Speed = { 1f, 0.769231f, 0.591716f, 0.455166f };
    private static readonly float[] VWeight = { 1f, 0.666667f, 0.444444f, 0.296296f };

    private readonly float[,] polarity = new float[4, 4];
    private readonly Vector3[,] state = new Vector3[4, 4];
    private readonly Vector3[,] k1 = new Vector3[4, 4], k2 = new Vector3[4, 4];
    private readonly Vector3[,] k3 = new Vector3[4, 4], k4 = new Vector3[4, 4];
    private readonly Vector3[,] tmp = new Vector3[4, 4], dNext = new Vector3[4, 4];

    public void InitPolarity()
    {
        for (int r = 0; r < 4; r++)
        {
            int cx = r % 4, cy = (r + (r / 4)) % 4;
            for (int L = 0; L < 4; L++)
            {
                int bit = (Axis[L] == 0) ? ((cx >> BitLvl[L]) & 1)
                                         : ((cy >> BitLvl[L]) & 1);
                polarity[L, r] = (bit == 1) ? 1.0f : -1.0f;
            }
        }
    }

    private static Vector3 ChuaDeriv(Vector3 s)
    {
        float g = M1 * s.x + 0.5f * (M0 - M1)
                * (Mathf.Abs(s.x + 1f) - Mathf.Abs(s.x - 1f));
        return new Vector3(Alpha * (s.y - s.x - g), s.x - s.y + s.z, -Beta * s.y);
    }

    private void StageIndependentDeriv(Vector3[,] st, Vector3[,] dout)
    {
        for (int L = 0; L < 4; L++)
        {
            Vector3 sRef = Vector3.zero;
            for (int r = 0; r < 4; r++) sRef += polarity[L, r] * st[L, r];
            sRef *= 0.25f; // Stage-independent mean-field reference
            for (int r = 0; r < 4; r++)
            {
                Vector3 f = ChuaDeriv(st[L, r]);
                Vector3 sync = couplingK * (polarity[L, r] * sRef - st[L, r]);
                dout[L, r] = Speed[L] * (f + sync);
            }
        }
    }

    public void StepRK4()
    {
        float h = FixedDt * BaseTimeScale; // dt_chua = 0.008
        StageIndependentDeriv(state, k1);
        for (int L = 0; L < 4; L++)
            for (int r = 0; r < 4; r++) tmp[L, r] = state[L, r] + 0.5f * h * k1[L, r];
        StageIndependentDeriv(tmp, k2);
        for (int L = 0; L < 4; L++)
            for (int r = 0; r < 4; r++) tmp[L, r] = state[L, r] + 0.5f * h * k2[L, r];
        StageIndependentDeriv(tmp, k3);
        for (int L = 0; L < 4; L++)
            for (int r = 0; r < 4; r++) tmp[L, r] = state[L, r] + h * k3[L, r];
        StageIndependentDeriv(tmp, k4);
        for (int L = 0; L < 4; L++)
            for (int r = 0; r < 4; r++)
                state[L, r] += (h / 6f) * (k1[L, r] + 2f * k2[L, r]
                             + 2f * k3[L, r] + k4[L, r]);
    }

    private void StateToSimRef(Vector3[,] st, Vector3[,] dNorm, int r,
        out float xRef, out float yRef, out float vx, out float vy)
    {
        float rx = 2f, ry = 2f, drx = 0f, dry = 0f;
        for (int L = 0; L < 4; L++)
        {
            float u = (st[L, r].x / 3f) * ScaleGain;
            float v = (st[L, r].y * 0.55f) * ScaleGain;
            float du = (dNorm[L, r].x / 3f) * ScaleGain;
            float dv = (dNorm[L, r].y * 0.55f) * ScaleGain;
            if (Axis[L] == 0) {
                rx += Scale[L] * u;           ry += Scale[L] * v * VWeight[L];
                drx += Scale[L] * du;         dry += Scale[L] * dv * VWeight[L];
            } else {
                rx += -Scale[L] * v * VWeight[L]; ry += Scale[L] * u;
                drx += -Scale[L] * dv * VWeight[L]; dry += Scale[L] * du;
            }
        }
        float gx = Mathf.Clamp(rx, 0.01f, 3.99f), gy = Mathf.Clamp(ry, 0.01f, 3.99f);
        xRef = CellUnits * (gx - 2f); yRef = CellUnits * (gy - 2f);
        float vs = CellUnits * BaseTimeScale;
        vx = (rx > 0.01f && rx < 3.99f) ? drx * vs : 0f;
        vy = (ry > 0.01f && ry < 3.99f) ? dry * vs : 0f;
    }

    public void ApplyKanayamaControl(Cube cube, int r)
    {
        StageIndependentDeriv(state, dNext);
        StateToSimRef(state, dNext, r, out float xRef, out float yRef,
                      out float dxRef, out float dyRef);
        StateToSimRef(state, k1, r, out _, out _, out float vxPrev, out float vyPrev);
        float ddxRef = (dxRef - vxPrev) / FixedDt, ddyRef = (dyRef - vyPrev) / FixedDt;

        // Convert toio mat coordinates to right-handed simulator frame
        float xRob = (cube.x - 250f) / UnifiedMatScale;
        float yRob = -(cube.y - 250f) / UnifiedMatScale;
        float th = Mathf.Repeat(-cube.angle * Mathf.Deg2Rad + Mathf.PI, 2f * Mathf.PI)
                 - Mathf.PI;

        // Kanayama tracking law with low-speed floor and omega_ref clamp
        float ex = Mathf.Cos(th) * (xRef - xRob) + Mathf.Sin(th) * (yRef - yRob);
        float ey = -Mathf.Sin(th) * (xRef - xRob) + Mathf.Cos(th) * (yRef - yRob);
        float v2 = dxRef * dxRef + dyRef * dyRef, vRef = Mathf.Sqrt(v2);
        float thRef = (vRef > 1e-3f) ? Mathf.Atan2(dyRef, dxRef) : th;
        float eTh = Mathf.Repeat(thRef - th + Mathf.PI, 2f * Mathf.PI) - Mathf.PI;
        float wRef = Mathf.Clamp((dxRef * ddyRef - dyRef * ddxRef)
                                 / Mathf.Max(v2, 1e-4f), -6f, 6f);
        float vCmd = vRef * Mathf.Cos(eTh) + gainKx * ex;
        float wCmd = wRef + gainKy * vRef * ey + gainKtheta * Mathf.Sin(eTh);

        // Convert (vCmd, wCmd) to left/right toio motor commands in [-115, 115]
        float uFwd = (vCmd * UnifiedMatScale) / VDotOverU;
        float uRot = -wCmd * TireWidthDot / (2f * VDotOverU);
        int uL = Mathf.Clamp(Mathf.RoundToInt(uFwd + uRot), -115, 115);
        int uR = Mathf.Clamp(Mathf.RoundToInt(uFwd - uRot), -115, 115);
        cube.Move(uL, uR, 100);
    }
}
