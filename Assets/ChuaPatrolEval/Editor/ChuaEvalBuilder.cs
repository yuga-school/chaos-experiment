using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering.Universal;
using toio.Simulator;

namespace ChuaPatrolEval.Editor
{
    public static class ChuaEvalBuilder
    {
        private const string ScenePath = "Assets/ChuaPatrolEval/ChuaPatrolEval.unity";
        private const string StagePrefabPath = "Assets/toio-sdk/Scripts/Simulator/Prefabs/Stage.prefab";
        private const string CubePrefabPath = "Assets/toio-sdk/Scripts/Simulator/Prefabs/Cube.prefab";
        private const string BuildExePath = "BuildEval/ChuaPatrolEval.exe";

        [MenuItem("ChuaEval/Build Evaluation Player")]
        public static void BuildEvalPlayer()
        {
            CreateEvalScene();

            string buildDir = Path.GetDirectoryName(BuildExePath);
            if (!string.IsNullOrEmpty(buildDir) && !Directory.Exists(buildDir))
            {
                Directory.CreateDirectory(buildDir);
            }

            var options = new BuildPlayerOptions
            {
                scenes = new[] { ScenePath },
                locationPathName = BuildExePath,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None
            };

            var report = BuildPipeline.BuildPlayer(options);
            if (report.summary.result != UnityEditor.Build.Reporting.BuildResult.Succeeded)
            {
                Debug.LogError($"[ChuaEvalBuilder] Build failed: {report.summary.result}");
                EditorApplication.Exit(1);
                return;
            }

            Debug.Log($"[ChuaEvalBuilder] Build succeeded: {BuildExePath} ({report.summary.totalSize / (1024 * 1024)} MB)");
        }

        private static void CreateEvalScene()
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);

            // Instantiate Stage.prefab at exact 1:1 physical scale
            var stagePrefab = AssetDatabase.LoadAssetAtPath<GameObject>(StagePrefabPath);
            if (stagePrefab == null) throw new FileNotFoundException($"Missing prefab: {StagePrefabPath}");
            var stageObj = (GameObject)PrefabUtility.InstantiatePrefab(stagePrefab);
            stageObj.name = "Stage";
            stageObj.transform.position = Vector3.zero;
            stageObj.transform.localScale = Vector3.one;

            // Ensure URP Additional Data components on Stage camera and lights
            foreach (var cam in stageObj.GetComponentsInChildren<Camera>(true))
            {
                if (cam.GetComponent<UniversalAdditionalCameraData>() == null)
                    cam.gameObject.AddComponent<UniversalAdditionalCameraData>();
            }
            foreach (var lgt in stageObj.GetComponentsInChildren<Light>(true))
            {
                if (lgt.GetComponent<UniversalAdditionalLightData>() == null)
                    lgt.gameObject.AddComponent<UniversalAdditionalLightData>();
            }

            var targetPole = stageObj.transform.Find("TargetPole");
            if (targetPole != null) targetPole.gameObject.SetActive(false);

            // Instantiate 4 Cube.prefab robots
            var cubePrefab = AssetDatabase.LoadAssetAtPath<GameObject>(CubePrefabPath);
            if (cubePrefab == null) throw new FileNotFoundException($"Missing prefab: {CubePrefabPath}");

            Vector3[] initPos =
            {
                new Vector3(-0.12f, 0f, -0.12f),
                new Vector3( 0.12f, 0f, -0.12f),
                new Vector3(-0.12f, 0f,  0.12f),
                new Vector3( 0.12f, 0f,  0.12f)
            };

            for (int r = 0; r < 4; r++)
            {
                var cubeObj = (GameObject)PrefabUtility.InstantiatePrefab(cubePrefab);
                cubeObj.name = $"cube_{r}";
                cubeObj.transform.position = initPos[r];
                cubeObj.transform.rotation = Quaternion.Euler(0f, 90f, 0f);
                var tracker = cubeObj.AddComponent<CubeContactTracker>();
                tracker.robotId = r;
            }

            // Create Controller GameObject
            var ctrlObj = new GameObject("HierarchicalChuaPatrolController");
            ctrlObj.AddComponent<HierarchicalChuaPatrolController>();

            EditorSceneManager.SaveScene(scene, ScenePath);
            AssetDatabase.Refresh();
            Debug.Log($"[ChuaEvalBuilder] Created and saved scene: {ScenePath}");
        }
    }
}
