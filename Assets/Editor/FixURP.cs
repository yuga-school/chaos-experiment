using UnityEngine;
using UnityEditor;

[InitializeOnLoad]
public class FixURP
{
    static FixURP()
    {
        EditorApplication.delayCall += DoFix;
    }

    static void DoFix()
    {
        Shader urpLit = Shader.Find("Universal Render Pipeline/Lit");
        if (urpLit == null) return;

        string[] guids = AssetDatabase.FindAssets("t:Material", new[] { "Assets/toio-sdk" });
        bool changed = false;

        foreach (string guid in guids)
        {
            string path = AssetDatabase.GUIDToAssetPath(guid);
            Material mat = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (mat != null && mat.shader != null)
            {
                if (mat.shader.name == "Standard" || mat.shader.name == "Unlit/Texture" || mat.shader.name == "Unlit/Color" || mat.shader.name == "Hidden/InternalErrorShader")
                {
                    mat.shader = urpLit;
                    EditorUtility.SetDirty(mat);
                    changed = true;
                }
            }
        }

        if (changed)
        {
            AssetDatabase.SaveAssets();
            Debug.LogWarning("============== [自動修正完了] toio SDKのピンク色（マゼンタ）バグを修正し、URP用シェーダーにアップグレードしました！ ==============");
        }
    }
}
