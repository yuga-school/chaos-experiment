using UnityEngine;
using toio;
using toio.Simulator;
using System.Collections.Generic;

namespace toio.tutorial
{
    public class NavigatorBasic : MonoBehaviour
    {
        [Header("Rössler Parameters")]
        public float a = 0.2f;
        public float b = 0.2f;
        public float c = 5.7f;

        [Header("Initial State (x, y, z)")]
        public float x = 1.0f;
        public float y = 1.0f;
        public float z = 1.0f;

        [Header("Simulation & Rendering Settings")]
        public float simSpeed = 1.0f;
        public float matScale = 10.0f;
        public float matOffsetX = 250f;
        public float matOffsetY = 250f;

        [Header("Toio Control Settings")]
        public float moveSpeedBase = 35.0f;
        public float rotateGain = 0.5f;

        private Cube cube;
        private bool isConnected = false;
        private Mat matObject;

        private LineRenderer idealLineRenderer;
        private List<Vector3> idealWorldPoints = new List<Vector3>();

        private LineRenderer robotLineRenderer;
        private List<Vector3> robotWorldPoints = new List<Vector3>();

        private float toioTimer = 0f;
        private const float TOIO_INTERVAL = 0.05f;

        async void Start()
        {
            matObject = FindObjectOfType<Mat>();
            Shader urpUnlit = Shader.Find("Universal Render Pipeline/Unlit") ?? Shader.Find("Unlit/Color");

            GameObject idealObj = new GameObject("IdealRösslerTrajectory");
            idealObj.transform.SetParent(this.transform);
            idealLineRenderer = idealObj.AddComponent<LineRenderer>();
            idealLineRenderer.material = new Material(urpUnlit);
            idealLineRenderer.material.color = Color.green;
            idealLineRenderer.startColor = Color.green;
            idealLineRenderer.endColor = Color.green;
            idealLineRenderer.startWidth = 0.006f;
            idealLineRenderer.endWidth = 0.006f;
            idealLineRenderer.useWorldSpace = true;
            idealLineRenderer.positionCount = 0;

            GameObject robotObj = new GameObject("RobotTrajectory");
            robotObj.transform.SetParent(this.transform);
            robotLineRenderer = robotObj.AddComponent<LineRenderer>();
            robotLineRenderer.material = new Material(urpUnlit);
            robotLineRenderer.material.color = Color.cyan;
            robotLineRenderer.startColor = Color.cyan;
            robotLineRenderer.endColor = Color.cyan;
            robotLineRenderer.startWidth = 0.008f;
            robotLineRenderer.endWidth = 0.008f;
            robotLineRenderer.useWorldSpace = true;
            robotLineRenderer.positionCount = 0;

            try
            {
                var scanner = new CubeScanner();
                var peripheral = await scanner.NearestScan();
                if (peripheral != null)
                {
                    cube = await new CubeConnecter().Connect(peripheral);
                    if (cube != null)
                    {
                        cube.TurnLedOn(0, 255, 255, 0);
                        isConnected = true;
                    }
                }
            }
            catch (System.Exception ex)
            {
                Debug.LogWarning("Toio connection bypassed: " + ex.Message);
            }
        }

        void Update()
        {
            float dt_math = Time.deltaTime * simSpeed;
            StepRosslerRK4(dt_math);

            float targetMatX = matOffsetX + x * matScale;
            float targetMatY = matOffsetY + y * matScale;

            Vector3 idealWorldPos = ConvertMatToUnityCoord(targetMatX, targetMatY, 0.004f);
            idealWorldPoints.Add(idealWorldPos);
            idealLineRenderer.positionCount = idealWorldPoints.Count;
            idealLineRenderer.SetPosition(idealWorldPoints.Count - 1, idealWorldPos);

            if (isConnected && cube != null)
            {
                toioTimer += Time.deltaTime;
                if (toioTimer >= TOIO_INTERVAL)
                {
                    toioTimer = 0f;

                    DriveToioToTarget(targetMatX, targetMatY);

                    Vector3 robotWorldPos = ConvertMatToUnityCoord(cube.x, cube.y, 0.006f);
                    robotWorldPoints.Add(robotWorldPos);
                    robotLineRenderer.positionCount = robotWorldPoints.Count;
                    robotLineRenderer.SetPosition(robotWorldPoints.Count - 1, robotWorldPos);
                }
            }
        }

        private void DriveToioToTarget(float targetX, float targetY)
        {
            float diffX = targetX - cube.x;
            float diffY = targetY - cube.y;
            float dist = Mathf.Sqrt(diffX * diffX + diffY * diffY);

            float targetAngleDeg = Mathf.Atan2(diffY, diffX) * Mathf.Rad2Deg;
            float angleDiff = Mathf.DeltaAngle(cube.angle, targetAngleDeg);

            float v = moveSpeedBase;
            if (dist < 15f) v = Mathf.Max(15f, dist * 2.0f);

            float w = rotateGain * angleDiff;
            float maxW = v * 0.4f;
            w = Mathf.Clamp(w, -maxW, maxW);

            int left = Mathf.RoundToInt(v + w);
            int right = Mathf.RoundToInt(v - w);

            cube.Move(left, right, 100);
        }

        private Vector3 RosslerDerivatives(float rx, float ry, float rz)
        {
            float dx = -ry - rz;
            float dy = rx + a * ry;
            float dz = b + rz * (rx - c);
            return new Vector3(dx, dy, dz);
        }

        private void StepRosslerRK4(float h)
        {
            Vector3 k1 = RosslerDerivatives(x, y, z);
            Vector3 k2 = RosslerDerivatives(x + 0.5f * h * k1.x, y + 0.5f * h * k1.y, z + 0.5f * h * k1.z);
            Vector3 k3 = RosslerDerivatives(x + 0.5f * h * k2.x, y + 0.5f * h * k2.y, z + 0.5f * h * k2.z);
            Vector3 k4 = RosslerDerivatives(x + h * k3.x, y + h * k3.y, z + h * k3.z);

            x += (h / 6.0f) * (k1.x + 2f * k2.x + 2f * k3.x + k4.x);
            y += (h / 6.0f) * (k1.y + 2f * k2.y + 2f * k3.y + k4.y);
            z += (h / 6.0f) * (k1.z + 2f * k2.z + 2f * k3.z + k4.z);
        }

        private Vector3 ConvertMatToUnityCoord(float mx, float my, float heightOffset)
        {
            Vector3 pos = Mat.MatCoord2UnityCoord(mx, my, matObject);
            pos.y = heightOffset;
            return pos;
        }
    }
}
