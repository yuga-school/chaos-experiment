using UnityEngine;

namespace ChuaPatrolEval
{
    /// <summary>
    /// Tracks physical cube-to-cube collider contacts during evaluation.
    /// Counts each pair contact once (robotId < other.robotId).
    /// </summary>
    public class CubeContactTracker : MonoBehaviour
    {
        public int robotId = -1;
        public bool countingEnabled = false;
        public int contactCount = 0;

        public void ResetCount()
        {
            contactCount = 0;
        }

        private void OnCollisionEnter(Collision collision)
        {
            if (!countingEnabled) return;
            var other = collision.gameObject.GetComponentInParent<CubeContactTracker>();
            if (other != null && other.robotId > this.robotId)
            {
                contactCount++;
            }
        }
    }
}
