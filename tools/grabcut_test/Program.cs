using System;
using System.Diagnostics;
using System.IO;
using MRHighlight;

// Batch runner for tests: reads jobs from a binary file, writes masks to another.
// Input:  int32 N, then per job: int32 w,h,rx,ry,rw,rh,iters, then w*h*3 bytes.
// Output: per job: int32 ok, int32 ms, w*h bytes (0/255), int32 npoints, then npoints*2 float32 (x,y outline).
static class Program
{
    static int Main(string[] args)
    {
        if (args.Length < 2) { Console.Error.WriteLine("usage: grabcut_test in.bin out.bin"); return 2; }
        using var inp = new BinaryReader(File.OpenRead(args[0]));
        using var outp = new BinaryWriter(File.Create(args[1]));
        int n = inp.ReadInt32();
        for (int j = 0; j < n; j++)
        {
            int w = inp.ReadInt32(), h = inp.ReadInt32(), rx = inp.ReadInt32(), ry = inp.ReadInt32();
            int rw = inp.ReadInt32(), rh = inp.ReadInt32(), iters = inp.ReadInt32();
            byte[] rgb = inp.ReadBytes(w * h * 3);
            var sw = Stopwatch.StartNew();
            byte[] m = GrabCutLite.Run(rgb, w, h, rx, ry, rw, rh, iters);
            sw.Stop();
            outp.Write(m != null ? 1 : 0);
            outp.Write((int)sw.ElapsedMilliseconds);
            outp.Write(m ?? new byte[w * h]);
            float[] poly = m != null ? OutlineGeometry.Extract(m, w, h, 1.5f) : null;
            int np = poly != null ? poly.Length / 2 : 0;
            outp.Write(np);
            for (int i = 0; i < np * 2; i++) outp.Write(poly[i]);
        }
        return 0;
    }
}
