using System;
using System.Collections.Generic;

namespace MRHighlight
{
    /// <summary>
    /// Mask -> closed outer outline polygon (plain C#, no Unity dependency).
    /// Keeps the largest connected blob, fills its holes (outer outline only), traces the boundary, simplifies it.
    /// Pixel coordinates are the mask's own (row 0 = first row of the array), returned as pixel centres.
    /// </summary>
    public static class OutlineGeometry
    {
        // clockwise with y up: W, NW, N, NE, E, SE, S, SW
        static readonly int[] Dx = { -1, -1, 0, 1, 1, 1, 0, -1 };
        static readonly int[] Dy = { 0, 1, 1, 1, 0, -1, -1, -1 };

        /// <returns>flattened x0,y0,x1,y1,... of a closed polygon (last point not repeated), or null if the mask is empty</returns>
        public static float[] Extract(byte[] mask, int w, int h, float epsilon)
        {
            var blob = LargestBlob(mask, w, h);
            if (blob == null) return null;
            FillHoles(blob, w, h);
            var contour = Trace(blob, w, h);
            if (contour == null || contour.Count < 3) return null;
            var pts = Simplify(contour, epsilon);
            var res = new float[pts.Count * 2];
            for (int i = 0; i < pts.Count; i++) { res[i * 2] = pts[i].x + 0.5f; res[i * 2 + 1] = pts[i].y + 0.5f; }
            return res;
        }

        /// <summary>Largest 8-connected foreground blob as a 0/1 array, or null if the mask is empty.</summary>
        public static byte[] LargestBlob(byte[] mask, int w, int h)
        {
            int n = w * h;
            var label = new int[n];
            var stack = new int[n];
            int best = 0, bestId = 0, id = 0;
            for (int s = 0; s < n; s++)
            {
                if (mask[s] == 0 || label[s] != 0) continue;
                id++;
                int sp = 0, count = 0;
                stack[sp++] = s; label[s] = id;
                while (sp > 0)
                {
                    int p = stack[--sp]; count++;
                    int px = p % w, py = p / w;
                    for (int d = 0; d < 8; d++)
                    {
                        int qx = px + Dx[d], qy = py + Dy[d];
                        if (qx < 0 || qy < 0 || qx >= w || qy >= h) continue;
                        int q = qy * w + qx;
                        if (mask[q] == 0 || label[q] != 0) continue;
                        label[q] = id; stack[sp++] = q;
                    }
                }
                if (count > best) { best = count; bestId = id; }
            }
            if (best == 0) return null;
            var blob = new byte[n];
            for (int i = 0; i < n; i++) if (label[i] == bestId) blob[i] = 1;
            return blob;
        }

        /// <summary>Sets every background pixel that cannot reach the image border (4-connected) to foreground.</summary>
        public static void FillHoles(byte[] blob, int w, int h)
        {
            int n = w * h;
            var reached = new bool[n];
            var stack = new int[n];
            int sp = 0;
            for (int x = 0; x < w; x++) { Push(blob, reached, stack, ref sp, x); Push(blob, reached, stack, ref sp, (h - 1) * w + x); }
            for (int y = 0; y < h; y++) { Push(blob, reached, stack, ref sp, y * w); Push(blob, reached, stack, ref sp, y * w + w - 1); }
            while (sp > 0)
            {
                int p = stack[--sp];
                int px = p % w, py = p / w;
                if (px > 0) Push(blob, reached, stack, ref sp, p - 1);
                if (px < w - 1) Push(blob, reached, stack, ref sp, p + 1);
                if (py > 0) Push(blob, reached, stack, ref sp, p - w);
                if (py < h - 1) Push(blob, reached, stack, ref sp, p + w);
            }
            for (int i = 0; i < n; i++) if (blob[i] == 0 && !reached[i]) blob[i] = 1;
        }

        static void Push(byte[] blob, bool[] reached, int[] stack, ref int sp, int p)
        {
            if (blob[p] != 0 || reached[p]) return;
            reached[p] = true; stack[sp++] = p;
        }

        /// <summary>Moore-neighbour boundary trace of the (single, hole-free) blob.</summary>
        public static List<(int x, int y)> Trace(byte[] blob, int w, int h)
        {
            int sx = -1, sy = -1;
            for (int y = 0; y < h && sx < 0; y++)
                for (int x = 0; x < w; x++)
                    if (blob[y * w + x] != 0) { sx = x; sy = y; break; }
            if (sx < 0) return null;

            var contour = new List<(int, int)> { (sx, sy) };
            int cx = sx, cy = sy;
            int bx = sx - 1, by = sy;                       // backtrack pixel: background, west of the start
            int guard = w * h * 4;
            while (guard-- > 0)
            {
                int start = 0;
                for (int d = 0; d < 8; d++) if (cx + Dx[d] == bx && cy + Dy[d] == by) { start = d; break; }
                int found = -1;
                for (int k = 1; k <= 8; k++)
                {
                    int d = (start + k) % 8;
                    int nx = cx + Dx[d], ny = cy + Dy[d];
                    if (nx >= 0 && ny >= 0 && nx < w && ny < h && blob[ny * w + nx] != 0) { found = d; break; }
                }
                if (found < 0) break;                       // single pixel
                int prev = (found + 7) % 8;
                bx = cx + Dx[prev]; by = cy + Dy[prev];
                cx += Dx[found]; cy += Dy[found];
                if (cx == sx && cy == sy) break;
                contour.Add((cx, cy));
            }
            return contour;
        }

        /// <summary>Douglas-Peucker for a closed polyline.</summary>
        public static List<(int x, int y)> Simplify(List<(int x, int y)> pts, float epsilon)
        {
            int n = pts.Count;
            if (n < 8 || epsilon <= 0f) return pts;
            // split the loop at two far-apart points
            int a = 0, b = 0; long far = -1;
            for (int i = 1; i < n; i++)
            {
                long dx = pts[i].x - pts[0].x, dy = pts[i].y - pts[0].y, d = dx * dx + dy * dy;
                if (d > far) { far = d; b = i; }
            }
            var keep = new bool[n];
            keep[a] = keep[b] = true;
            Dp(pts, a, b, epsilon, keep);
            // second chain wraps around: handle by index mapping
            var chain = new List<(int x, int y)>();
            for (int i = b; i < n; i++) chain.Add(pts[i]);
            chain.Add(pts[0]);
            var keep2 = new bool[chain.Count];
            keep2[0] = keep2[chain.Count - 1] = true;
            Dp(chain, 0, chain.Count - 1, epsilon, keep2);

            var res = new List<(int, int)>();
            for (int i = a; i <= b; i++) if (keep[i]) res.Add(pts[i]);
            for (int i = 1; i < chain.Count - 1; i++) if (keep2[i]) res.Add(chain[i]);
            return res;
        }

        static void Dp(List<(int x, int y)> p, int i0, int i1, float eps, bool[] keep)
        {
            // iterative to avoid deep recursion
            var stack = new Stack<(int, int)>();
            stack.Push((i0, i1));
            while (stack.Count > 0)
            {
                var (s, e) = stack.Pop();
                if (e <= s + 1) continue;
                double ax = p[s].x, ay = p[s].y, bx = p[e].x, by = p[e].y;
                double dx = bx - ax, dy = by - ay, len2 = dx * dx + dy * dy;
                double maxD = -1; int idx = -1;
                for (int i = s + 1; i < e; i++)
                {
                    double d;
                    if (len2 < 1e-9) d = Math.Sqrt((p[i].x - ax) * (p[i].x - ax) + (p[i].y - ay) * (p[i].y - ay));
                    else d = Math.Abs((p[i].x - ax) * dy - (p[i].y - ay) * dx) / Math.Sqrt(len2);
                    if (d > maxD) { maxD = d; idx = i; }
                }
                if (maxD > eps)
                {
                    keep[idx] = true;
                    stack.Push((s, idx)); stack.Push((idx, e));
                }
            }
        }
    }
}
