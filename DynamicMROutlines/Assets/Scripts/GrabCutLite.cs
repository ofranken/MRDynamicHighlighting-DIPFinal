using System;
using System.Collections.Generic;

namespace MRHighlight
{
    /// <summary>
    /// GrabCut in plain C# (no Unity dependency, so it can be tested outside Unity). Follows OpenCV's cv::grabCut with
    /// GC_INIT_WITH_RECT: 5-component colour GMMs for foreground/background, 8-neighbour smoothness term, min-cut by
    /// Boykov-Kolmogorov max-flow. Not bit-identical to OpenCV (k-means seeding differs) but the same algorithm.
    /// </summary>
    public static class GrabCutLite
    {
        const int K = 5;
        const byte BGD = 0, FGD = 1, PR_BGD = 2, PR_FGD = 3;
        const double Eps = 2.220446049250313e-16;

        /// <param name="rgb">w*h*3 bytes, any consistent channel order (R,G,B or B,G,R)</param>
        /// <param name="rx,ry,rw,rh">initial box in pixels; everything outside is sure background</param>
        /// <returns>w*h bytes, 255 = foreground, or null if the input was unusable</returns>
        public static byte[] Run(byte[] rgb, int w, int h, int rx, int ry, int rw, int rh, int iterations = 5, double gamma = 50.0)
        {
            if (rgb == null || rgb.Length < w * h * 3 || w < 3 || h < 3) return null;
            int x0 = Math.Max(rx, 0), y0 = Math.Max(ry, 0);
            int x1 = Math.Min(rx + rw, w), y1 = Math.Min(ry + rh, h);
            if (x1 - x0 < 2 || y1 - y0 < 2) return null;

            int n = w * h;
            var mask = new byte[n];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                    mask[y * w + x] = (x >= x0 && x < x1 && y >= y0 && y < y1) ? PR_FGD : BGD;

            double lambda = 9 * gamma;
            CalcNWeights(rgb, w, h, gamma, out var leftW, out var upleftW, out var upW, out var uprightW);

            var bgd = new Gmm();
            var fgd = new Gmm();
            var comp = new int[n];
            if (!InitGmms(rgb, mask, n, bgd, fgd, comp)) return null;

            var graph = new Graph(w, h, leftW, upleftW, upW, uprightW);

            for (int it = 0; it < iterations; it++)
            {
                // assign each pixel to its most likely component
                for (int i = 0; i < n; i++)
                {
                    double c0 = rgb[i * 3], c1 = rgb[i * 3 + 1], c2 = rgb[i * 3 + 2];
                    comp[i] = IsBg(mask[i]) ? bgd.WhichComponent(c0, c1, c2) : fgd.WhichComponent(c0, c1, c2);
                }
                // re-learn the GMMs
                bgd.BeginLearning(); fgd.BeginLearning();
                for (int i = 0; i < n; i++)
                {
                    double c0 = rgb[i * 3], c1 = rgb[i * 3 + 1], c2 = rgb[i * 3 + 2];
                    if (IsBg(mask[i])) bgd.AddSample(comp[i], c0, c1, c2); else fgd.AddSample(comp[i], c0, c1, c2);
                }
                bgd.EndLearning(); fgd.EndLearning();

                // graph: terminal weights from the GMMs, then min-cut
                graph.Reset();
                for (int i = 0; i < n; i++)
                {
                    double fromSource, toSink;
                    byte m = mask[i];
                    if (m == PR_BGD || m == PR_FGD)
                    {
                        double c0 = rgb[i * 3], c1 = rgb[i * 3 + 1], c2 = rgb[i * 3 + 2];
                        fromSource = -Math.Log(Math.Max(bgd.Prob(c0, c1, c2), 1e-300));
                        toSink = -Math.Log(Math.Max(fgd.Prob(c0, c1, c2), 1e-300));
                    }
                    else if (m == BGD) { fromSource = 0; toSink = lambda; }
                    else { fromSource = lambda; toSink = 0; }
                    graph.nodeWeight[i] = fromSource - toSink;
                }
                graph.MaxFlow();
                for (int i = 0; i < n; i++)
                {
                    if (mask[i] == PR_BGD || mask[i] == PR_FGD)
                        mask[i] = graph.InSourceSegment(i) ? PR_FGD : PR_BGD;
                }
            }

            var outMask = new byte[n];
            for (int i = 0; i < n; i++) outMask[i] = (mask[i] == FGD || mask[i] == PR_FGD) ? (byte)255 : (byte)0;
            return outMask;
        }

        static bool IsBg(byte m) => m == BGD || m == PR_BGD;

        // ---------------------------------------------------------------- smoothness weights
        static void CalcNWeights(byte[] img, int w, int h, double gamma,
            out double[] leftW, out double[] upleftW, out double[] upW, out double[] uprightW)
        {
            double beta = 0;
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int i = y * w + x;
                    if (x > 0) beta += Diff2(img, i, i - 1);
                    if (y > 0 && x > 0) beta += Diff2(img, i, i - w - 1);
                    if (y > 0) beta += Diff2(img, i, i - w);
                    if (y > 0 && x < w - 1) beta += Diff2(img, i, i - w + 1);
                }
            if (beta <= Eps) beta = 0;
            else beta = 1.0 / (2 * beta / (4.0 * w * h - 3.0 * w - 3.0 * h + 2));

            double gdiv = gamma / Math.Sqrt(2.0);
            leftW = new double[w * h]; upleftW = new double[w * h]; upW = new double[w * h]; uprightW = new double[w * h];
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++)
                {
                    int i = y * w + x;
                    if (x > 0) leftW[i] = gamma * Math.Exp(-beta * Diff2(img, i, i - 1));
                    if (y > 0 && x > 0) upleftW[i] = gdiv * Math.Exp(-beta * Diff2(img, i, i - w - 1));
                    if (y > 0) upW[i] = gamma * Math.Exp(-beta * Diff2(img, i, i - w));
                    if (y > 0 && x < w - 1) uprightW[i] = gdiv * Math.Exp(-beta * Diff2(img, i, i - w + 1));
                }
        }

        static double Diff2(byte[] img, int a, int b)
        {
            double d0 = img[a * 3] - img[b * 3], d1 = img[a * 3 + 1] - img[b * 3 + 1], d2 = img[a * 3 + 2] - img[b * 3 + 2];
            return d0 * d0 + d1 * d1 + d2 * d2;
        }

        // ---------------------------------------------------------------- GMM
        sealed class Gmm
        {
            public readonly double[] coefs = new double[K], mean = new double[K * 3], cov = new double[K * 9];
            readonly double[] inv = new double[K * 9], det = new double[K];
            readonly double[] sums = new double[K * 3], prods = new double[K * 9];
            readonly int[] counts = new int[K];
            int total;

            public double Prob(int ci, double c0, double c1, double c2)
            {
                if (coefs[ci] <= 0) return 0;
                double d0 = c0 - mean[ci * 3], d1 = c1 - mean[ci * 3 + 1], d2 = c2 - mean[ci * 3 + 2];
                int o = ci * 9;
                double mult =
                    d0 * (d0 * inv[o] + d1 * inv[o + 3] + d2 * inv[o + 6]) +
                    d1 * (d0 * inv[o + 1] + d1 * inv[o + 4] + d2 * inv[o + 7]) +
                    d2 * (d0 * inv[o + 2] + d1 * inv[o + 5] + d2 * inv[o + 8]);
                return 1.0 / Math.Sqrt(det[ci]) * Math.Exp(-0.5 * mult);
            }

            public double Prob(double c0, double c1, double c2)
            {
                double res = 0;
                for (int ci = 0; ci < K; ci++) res += coefs[ci] * Prob(ci, c0, c1, c2);
                return res;
            }

            public int WhichComponent(double c0, double c1, double c2)
            {
                int k = 0; double max = 0;
                for (int ci = 0; ci < K; ci++)
                {
                    double p = Prob(ci, c0, c1, c2);
                    if (p > max) { k = ci; max = p; }
                }
                return k;
            }

            public void BeginLearning()
            {
                Array.Clear(sums, 0, sums.Length); Array.Clear(prods, 0, prods.Length); Array.Clear(counts, 0, counts.Length);
                total = 0;
            }

            public void AddSample(int ci, double c0, double c1, double c2)
            {
                sums[ci * 3] += c0; sums[ci * 3 + 1] += c1; sums[ci * 3 + 2] += c2;
                int o = ci * 9;
                prods[o] += c0 * c0; prods[o + 1] += c0 * c1; prods[o + 2] += c0 * c2;
                prods[o + 3] += c1 * c0; prods[o + 4] += c1 * c1; prods[o + 5] += c1 * c2;
                prods[o + 6] += c2 * c0; prods[o + 7] += c2 * c1; prods[o + 8] += c2 * c2;
                counts[ci]++; total++;
            }

            public void EndLearning()
            {
                for (int ci = 0; ci < K; ci++)
                {
                    int cnt = counts[ci];
                    if (cnt == 0) { coefs[ci] = 0; continue; }
                    coefs[ci] = (double)cnt / total;
                    for (int i = 0; i < 3; i++) mean[ci * 3 + i] = sums[ci * 3 + i] / cnt;
                    for (int i = 0; i < 3; i++)
                        for (int j = 0; j < 3; j++)
                            cov[ci * 9 + i * 3 + j] = prods[ci * 9 + i * 3 + j] / cnt - mean[ci * 3 + i] * mean[ci * 3 + j];
                    CalcInverse(ci);
                }
            }

            void CalcInverse(int ci)
            {
                int o = ci * 9;
                double dtrm = Det3(o);
                double add = 0.01;
                while (dtrm <= Eps)
                {
                    cov[o] += add; cov[o + 4] += add; cov[o + 8] += add;
                    dtrm = Det3(o);
                    add *= 10;
                }
                det[ci] = dtrm;
                double c0 = cov[o], c1 = cov[o + 1], c2 = cov[o + 2], c3 = cov[o + 3], c4 = cov[o + 4],
                       c5 = cov[o + 5], c6 = cov[o + 6], c7 = cov[o + 7], c8 = cov[o + 8];
                inv[o] = (c4 * c8 - c5 * c7) / dtrm;
                inv[o + 3] = -(c3 * c8 - c5 * c6) / dtrm;
                inv[o + 6] = (c3 * c7 - c4 * c6) / dtrm;
                inv[o + 1] = -(c1 * c8 - c2 * c7) / dtrm;
                inv[o + 4] = (c0 * c8 - c2 * c6) / dtrm;
                inv[o + 7] = -(c0 * c7 - c1 * c6) / dtrm;
                inv[o + 2] = (c1 * c5 - c2 * c4) / dtrm;
                inv[o + 5] = -(c0 * c5 - c2 * c3) / dtrm;
                inv[o + 8] = (c0 * c4 - c1 * c3) / dtrm;
            }

            double Det3(int o) =>
                cov[o] * (cov[o + 4] * cov[o + 8] - cov[o + 5] * cov[o + 7])
                - cov[o + 1] * (cov[o + 3] * cov[o + 8] - cov[o + 5] * cov[o + 6])
                + cov[o + 2] * (cov[o + 3] * cov[o + 7] - cov[o + 4] * cov[o + 6]);
        }

        // k-means (k-means++ seeding) used once to initialise the two GMMs
        static bool InitGmms(byte[] img, byte[] mask, int n, Gmm bgd, Gmm fgd, int[] comp)
        {
            var bgIdx = new List<int>(); var fgIdx = new List<int>();
            for (int i = 0; i < n; i++) (IsBg(mask[i]) ? bgIdx : fgIdx).Add(i);
            if (bgIdx.Count == 0 || fgIdx.Count == 0) return false;

            var rng = new Random(12345);
            var bgLabels = KMeans(img, bgIdx, rng);
            var fgLabels = KMeans(img, fgIdx, rng);
            bgd.BeginLearning(); fgd.BeginLearning();
            for (int j = 0; j < bgIdx.Count; j++)
            {
                int i = bgIdx[j];
                bgd.AddSample(bgLabels[j], img[i * 3], img[i * 3 + 1], img[i * 3 + 2]);
                comp[i] = bgLabels[j];
            }
            for (int j = 0; j < fgIdx.Count; j++)
            {
                int i = fgIdx[j];
                fgd.AddSample(fgLabels[j], img[i * 3], img[i * 3 + 1], img[i * 3 + 2]);
                comp[i] = fgLabels[j];
            }
            bgd.EndLearning(); fgd.EndLearning();
            return true;
        }

        static int[] KMeans(byte[] img, List<int> idx, Random rng)
        {
            int m = idx.Count;
            int k = Math.Min(K, m);
            var labels = new int[m];
            var cen = new double[k * 3];
            var d2 = new double[m];

            // k-means++ seeding
            int first = rng.Next(m);
            SetCenter(img, idx[first], cen, 0);
            for (int j = 0; j < m; j++) d2[j] = Dist2(img, idx[j], cen, 0);
            for (int c = 1; c < k; c++)
            {
                double sum = 0;
                for (int j = 0; j < m; j++) sum += d2[j];
                int pick = 0;
                if (sum > 0)
                {
                    double r = rng.NextDouble() * sum, acc = 0;
                    for (int j = 0; j < m; j++) { acc += d2[j]; if (acc >= r) { pick = j; break; } }
                }
                else pick = rng.Next(m);
                SetCenter(img, idx[pick], cen, c);
                for (int j = 0; j < m; j++) d2[j] = Math.Min(d2[j], Dist2(img, idx[j], cen, c));
            }

            // Lloyd iterations
            var sums = new double[k * 3]; var cnt = new int[k];
            for (int iter = 0; iter < 10; iter++)
            {
                bool changed = false;
                Array.Clear(sums, 0, sums.Length); Array.Clear(cnt, 0, cnt.Length);
                for (int j = 0; j < m; j++)
                {
                    int best = 0; double bd = double.MaxValue;
                    for (int c = 0; c < k; c++)
                    {
                        double d = Dist2(img, idx[j], cen, c);
                        if (d < bd) { bd = d; best = c; }
                    }
                    if (labels[j] != best || iter == 0) changed = true;
                    labels[j] = best;
                    int p = idx[j] * 3;
                    sums[best * 3] += img[p]; sums[best * 3 + 1] += img[p + 1]; sums[best * 3 + 2] += img[p + 2];
                    cnt[best]++;
                }
                for (int c = 0; c < k; c++)
                    if (cnt[c] > 0)
                        for (int i = 0; i < 3; i++) cen[c * 3 + i] = sums[c * 3 + i] / cnt[c];
                if (!changed) break;
            }
            return labels;
        }

        static void SetCenter(byte[] img, int pixel, double[] cen, int c)
        {
            cen[c * 3] = img[pixel * 3]; cen[c * 3 + 1] = img[pixel * 3 + 1]; cen[c * 3 + 2] = img[pixel * 3 + 2];
        }

        static double Dist2(byte[] img, int pixel, double[] cen, int c)
        {
            double a = img[pixel * 3] - cen[c * 3], b = img[pixel * 3 + 1] - cen[c * 3 + 1], d = img[pixel * 3 + 2] - cen[c * 3 + 2];
            return a * a + b * b + d * d;
        }

        // ---------------------------------------------------------------- graph + Boykov-Kolmogorov max-flow
        sealed class Graph
        {
            const int TERMINAL = -1, ORPHAN = -2;
            readonly int n, nil;
            readonly int[] nodeFirst;                 // head of each node's edge list (0 = none)
            readonly int[] eDst, eNext;
            readonly double[] eCapBase, eCap;
            public readonly double[] nodeWeight;      // >0: source link capacity, <0: sink link capacity
            readonly int[] parent, nxt, ts, dist;
            readonly byte[] t;
            readonly List<int> orphans = new List<int>();

            public Graph(int w, int h, double[] leftW, double[] upleftW, double[] upW, double[] uprightW)
            {
                n = w * h; nil = n;
                nodeFirst = new int[n];
                int maxEdges = 2 + n * 8;
                eDst = new int[maxEdges]; eNext = new int[maxEdges]; eCapBase = new double[maxEdges];
                int ec = 2;                            // edge index 0 means "none"; edges come in pairs (e, e^1)
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                    {
                        int i = y * w + x;
                        if (x > 0) ec = AddEdges(ec, i, i - 1, leftW[i]);
                        if (x > 0 && y > 0) ec = AddEdges(ec, i, i - w - 1, upleftW[i]);
                        if (y > 0) ec = AddEdges(ec, i, i - w, upW[i]);
                        if (y > 0 && x < w - 1) ec = AddEdges(ec, i, i - w + 1, uprightW[i]);
                    }
                eCap = new double[ec];
                Array.Copy(eCapBase, eCap, ec);
                nodeWeight = new double[n];
                parent = new int[n + 1]; nxt = new int[n + 1]; ts = new int[n + 1]; dist = new int[n + 1];
                t = new byte[n + 1];
            }

            int AddEdges(int ec, int i, int j, double cap)
            {
                eDst[ec] = j; eNext[ec] = nodeFirst[i]; eCapBase[ec] = cap; nodeFirst[i] = ec; ec++;
                eDst[ec] = i; eNext[ec] = nodeFirst[j]; eCapBase[ec] = cap; nodeFirst[j] = ec; ec++;
                return ec;
            }

            public void Reset()
            {
                Array.Copy(eCapBase, eCap, eCap.Length);
                Array.Clear(nodeWeight, 0, nodeWeight.Length);
            }

            public bool InSourceSegment(int i) => t[i] == 0;

            public double MaxFlow()
            {
                double flow = 0;
                // terminal weights were folded into nodeWeight (source minus sink); the common part is flow already sent
                Array.Clear(t, 0, t.Length); Array.Clear(ts, 0, ts.Length); Array.Clear(dist, 0, dist.Length);
                for (int i = 0; i <= n; i++) nxt[i] = -1;
                orphans.Clear();

                int first = nil, last = nil;
                nxt[nil] = nil;
                for (int v = 0; v < n; v++)
                {
                    ts[v] = 0;
                    if (nodeWeight[v] != 0)
                    {
                        nxt[last] = v; last = v;
                        dist[v] = 1;
                        parent[v] = TERMINAL;
                        t[v] = (byte)(nodeWeight[v] < 0 ? 1 : 0);
                    }
                    else parent[v] = 0;
                }
                first = nxt[nil];
                nxt[last] = nil;
                nxt[nil] = -1;
                parent[nil] = 0;

                int currTs = 0;
                for (;;)
                {
                    int e0 = -1, ei, ej;
                    // grow S & T search trees, find an edge connecting them
                    while (first != nil)
                    {
                        int v = first;
                        if (parent[v] != 0)
                        {
                            int vt = t[v];
                            for (ei = nodeFirst[v]; ei != 0; ei = eNext[ei])
                            {
                                if (eCap[ei ^ vt] == 0) continue;
                                int u = eDst[ei];
                                if (parent[u] == 0)
                                {
                                    t[u] = (byte)vt; parent[u] = ei ^ 1; ts[u] = ts[v]; dist[u] = dist[v] + 1;
                                    if (nxt[u] == -1) { nxt[u] = nil; nxt[last] = u; last = u; }
                                    continue;
                                }
                                if (t[u] != vt) { e0 = ei ^ vt; break; }
                                if (dist[u] > dist[v] + 1 && ts[u] <= ts[v])
                                {
                                    parent[u] = ei ^ 1; ts[u] = ts[v]; dist[u] = dist[v] + 1;
                                }
                            }
                            if (e0 > 0) break;
                        }
                        first = nxt[first]; nxt[v] = -1;
                    }
                    if (e0 <= 0) break;

                    // find the minimum edge weight along the path
                    double minW = eCap[e0];
                    for (int k = 1; k >= 0; k--)
                    {
                        int v = eDst[e0 ^ k];
                        for (; ; v = eDst[ei])
                        {
                            if ((ei = parent[v]) < 0) break;
                            double wgt = eCap[ei ^ k];
                            if (wgt < minW) minW = wgt;
                        }
                        double tw = Math.Abs(nodeWeight[v]);
                        if (tw < minW) minW = tw;
                    }

                    // modify weights of the edges along the path and collect orphans
                    eCap[e0] -= minW;
                    eCap[e0 ^ 1] += minW;
                    flow += minW;
                    for (int k = 1; k >= 0; k--)
                    {
                        int v = eDst[e0 ^ k];
                        for (; ; v = eDst[ei])
                        {
                            if ((ei = parent[v]) < 0) break;
                            eCap[ei ^ (k ^ 1)] += minW;
                            eCap[ei ^ k] -= minW;
                            if (eCap[ei ^ k] == 0) { orphans.Add(v); parent[v] = ORPHAN; }
                        }
                        nodeWeight[v] += minW * (1 - k * 2);
                        if (nodeWeight[v] == 0) { orphans.Add(v); parent[v] = ORPHAN; }
                    }

                    // restore the search trees by finding new parents for the orphans
                    currTs++;
                    while (orphans.Count > 0)
                    {
                        int v = orphans[orphans.Count - 1];
                        orphans.RemoveAt(orphans.Count - 1);
                        int minDist = int.MaxValue; e0 = 0;
                        int vt = t[v];
                        for (ei = nodeFirst[v]; ei != 0; ei = eNext[ei])
                        {
                            if (eCap[ei ^ (vt ^ 1)] == 0) continue;
                            int u = eDst[ei];
                            if (t[u] != vt || parent[u] == 0) continue;

                            // compute the distance to the tree root
                            int d;
                            for (d = 0; ;)
                            {
                                if (ts[u] == currTs) { d += dist[u]; break; }
                                ej = parent[u]; d++;
                                if (ej < 0)
                                {
                                    if (ej == ORPHAN) d = int.MaxValue - 1;
                                    else { ts[u] = currTs; dist[u] = 1; }
                                    break;
                                }
                                u = eDst[ej];
                            }

                            // update the distance
                            if (++d < int.MaxValue)
                            {
                                if (d < minDist) { minDist = d; e0 = ei; }
                                for (u = eDst[ei]; ts[u] != currTs; u = eDst[parent[u]])
                                {
                                    ts[u] = currTs; dist[u] = --d;
                                }
                            }
                        }

                        parent[v] = e0;
                        if (e0 > 0)
                        {
                            ts[v] = currTs; dist[v] = minDist;
                            continue;
                        }

                        // no parent is found
                        ts[v] = 0;
                        for (ei = nodeFirst[v]; ei != 0; ei = eNext[ei])
                        {
                            int u = eDst[ei];
                            ej = parent[u];
                            if (t[u] != vt || ej == 0) continue;
                            if (eCap[ei ^ (vt ^ 1)] != 0 && nxt[u] == -1) { nxt[u] = nil; nxt[last] = u; last = u; }
                            if (ej > 0 && eDst[ej] == v)
                            {
                                orphans.Add(u);
                                parent[u] = ORPHAN;
                            }
                        }
                    }
                }
                return flow;
            }
        }
    }
}
