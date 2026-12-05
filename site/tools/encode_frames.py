"""Re-encode the CDM/WDM time-lapse frames for the site (visualisation only).

Input : D:/cargo-target/tmp/site_v5/movie/frames/{cdm,wdm}/{full,zoom}_XXX.jpg + frames.json
        (rendered by render_frames.py from the 128^3 / 20 Mpc/h seed-42 runs, M_hm = 3000 m_p WDM)
Output: site/assets/tl/{cdm,wdm}/{f,z}XXX.webp, site/assets/tl/poster_{cdm,wdm}.jpg,
        site/assets/timelapse.json (a, z, cosmic age for flat LCDM Om = 0.3, h = 0.7)

usage: python site/tools/encode_frames.py [--src DIR] [--full 640] [--zoom 420] [--q 55]
"""
import argparse, json, math, os
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SITE = os.path.dirname(HERE)

OM, OL, H = 0.3, 0.7, 0.7
HUBBLE_TIME_GYR = 977.792 / (100 * H)   # 1/H0 in Gyr


def age_gyr(a):
    """Cosmic time since the big bang, flat LCDM with matter + Lambda (radiation neglected)."""
    return 2.0 / (3.0 * math.sqrt(OL)) * HUBBLE_TIME_GYR * math.asinh(math.sqrt(OL / OM) * a ** 1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\cargo-target\tmp\site_v5\movie\frames")
    ap.add_argument("--full", type=int, default=640)
    ap.add_argument("--zoom", type=int, default=420)
    ap.add_argument("--q", type=int, default=55)
    ap.add_argument("--qz", type=int, default=52)
    a = ap.parse_args()
    out = os.path.join(SITE, "assets", "tl")
    meta = {}
    total = 0
    for m in ("cdm", "wdm"):
        os.makedirs(os.path.join(out, m), exist_ok=True)
        with open(os.path.join(a.src, m, "frames.json"), encoding="utf-8") as f:
            meta[m] = json.load(f)["frames"]
        for fr in meta[m]:
            i = fr["i"]
            for kind, key, px, q in (("full", "f", a.full, a.q), ("zoom", "z", a.zoom, a.qz)):
                im = Image.open(os.path.join(a.src, m, f"{kind}_{i:03d}.jpg")).convert("RGB")
                im = im.resize((px, px), Image.LANCZOS)
                p = os.path.join(out, m, f"{key}{i:03d}.webp")
                im.save(p, "WEBP", quality=q, method=6)
                total += os.path.getsize(p)
        # poster (last frame) as JPEG for instant first paint / no-WebP fallback
        im = Image.open(os.path.join(a.src, m, f"full_{len(meta[m]) - 1:03d}.jpg")).convert("RGB").resize((a.full, a.full), Image.LANCZOS)
        p = os.path.join(out, f"poster_{m}.jpg")
        im.save(p, "JPEG", quality=72, optimize=True, progressive=True)
        total += os.path.getsize(p)
    fc, fw = meta["cdm"], meta["wdm"]
    assert len(fc) == len(fw) and all(abs(x["a"] - y["a"]) < 1e-9 for x, y in zip(fc, fw))
    tl = dict(n=len(fc), box_mpc_h=20.0, zoom_mpc_h=4.0, n_particles="128^3", seed=42, m_hm_particles=3000, m_wdm_kev=0.28,
              cosmology=dict(omega_m=OM, omega_l=OL, h=H), age_now_gyr=round(age_gyr(1.0), 3),
              full_px=a.full, zoom_px=a.zoom,
              a=[round(x["a"], 5) for x in fc], z=[round(x["z"], 4) for x in fc], t_gyr=[round(age_gyr(x["a"]), 4) for x in fc])
    with open(os.path.join(SITE, "assets", "timelapse.json"), "w", encoding="utf-8") as f:
        json.dump(tl, f, separators=(",", ":"))
    print(f"wrote {4 * len(fc)} frames + 2 posters, {total / 1e6:.2f} MB; age(a=1) = {tl['age_now_gyr']} Gyr")


if __name__ == "__main__":
    main()
